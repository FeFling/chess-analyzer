# -*- coding: utf-8 -*-
"""Stockfish-Presets, Elo-Mapping und Analyse-Helfer."""
import os
import subprocess
import traceback
import chess
import chess.engine

from vision import UNICODE_PIECES

ELO_PRESETS = [
    "800 (Anfänger – sehr leicht)",
    "1100 (Leicht)",
    "1320 (Stockfish Min-Elo)",
    "1500 (Mittel)",
    "1700 (Fortgeschritten)",
    "1900 (Stark)",
    "2100 (Sehr stark)",
    "2400 (Meister-Niveau)",
    "Max (Volle Stärke)",
]


def elo_params(txt):
    """-> (UCI_LimitStrength, UCI_Elo, depth, time)"""
    if txt.startswith("Max"):
        return (False, None, 20, 3.0)
    try:
        elo = int(txt.split()[0])
    except Exception:
        return (True, 1500, None, 0.25)
    if elo < 1320:
        return (True, 1320, 1 if elo <= 900 else 2, 0.08)
    if elo <= 1500:
        return (True, elo, 6, 0.15)
    if elo <= 1900:
        return (True, elo, 10, 0.25)
    if elo <= 2200:
        return (True, elo, 13, 0.35)
    return (True, min(3190, elo), 16, 0.50)


def find_stockfish(app_dir, current_path=""):
    p = (current_path or "").strip()
    if p and os.path.isfile(p):
        return p
    try:
        for root_dir, dirs, files in os.walk(app_dir):
            if root_dir[len(app_dir):].count(os.sep) > 3:
                dirs[:] = []
                continue
            for fn in files:
                low = fn.lower()
                if low.startswith("stockfish") and (low.endswith(".exe") or "." not in low):
                    return os.path.join(root_dir, fn)
    except Exception:
        pass
    return p


class EngineManager:
    def __init__(self, lock):
        self.lock = lock
        self.engine = None
        self.cfg_key = None

    def close(self):
        with self.lock:
            try:
                if self.engine:
                    self.engine.quit()
            except Exception:
                pass
            self.engine = None
            self.cfg_key = None

    def ensure(self, path):
        if self.engine is not None:
            return
        if not path or not os.path.isfile(path):
            raise RuntimeError("Stockfish fehlt. Bitte stockfish.exe auswählen.")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.engine = chess.engine.SimpleEngine.popen_uci(path, **kw)
        self.cfg_key = None
        try:
            opts = {}
            if "Threads" in self.engine.options:
                opts["Threads"] = max(1, min(4, (os.cpu_count() or 2) - 1))
            if "Hash" in self.engine.options:
                opts["Hash"] = 128
            if opts:
                self.engine.configure(opts)
        except Exception:
            pass

    def configure_strength(self, use_limit, uci_elo):
        key = (use_limit, uci_elo)
        if key == self.cfg_key:
            return
        try:
            if use_limit and uci_elo is not None:
                opt = self.engine.options.get("UCI_Elo")
                elo = int(uci_elo)
                if opt is not None and opt.min is not None and opt.max is not None:
                    elo = max(int(opt.min), min(int(opt.max), elo))
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            else:
                self.engine.configure({"UCI_LimitStrength": False})
            self.cfg_key = key
        except Exception:
            traceback.print_exc()

    def think(self, board, my_color, settings, set_active_analysis, is_cancelled):
        use_limit, uci_elo, depth, tlim = elo_params(settings.get("elo", "1500 (Mittel)"))
        self.ensure(settings.get("engine_path", ""))
        self.configure_strength(use_limit, uci_elo)
        kw = {}
        if depth is not None:
            kw["depth"] = depth
        if tlim is not None:
            kw["time"] = tlim
        try:
            with self.engine.analysis(board, chess.engine.Limit(**kw), info=chess.engine.INFO_ALL) as an:
                set_active_analysis(an)
                if is_cancelled():
                    an.stop()
                best = an.wait()
                info = dict(an.info)
            set_active_analysis(None)
            if is_cancelled():
                return None
            pv = list(info.get("pv") or [])
            move = best.move if best and best.move else (pv[0] if pv else None)
            reply = None
            if settings.get("reply", True) and move is not None:
                if len(pv) > 1 and pv[0] == move:
                    reply = pv[1]
                else:
                    after = board.copy()
                    after.push(move)
                    if not after.is_game_over():
                        pv2 = self.engine.analyse(after, chess.engine.Limit(depth=10, time=0.12)).get("pv") or []
                        reply = pv2[0] if pv2 else None
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
            self.engine = None
            self.cfg_key = None
            set_active_analysis(None)
            raise RuntimeError("Stockfish wurde beendet – wird beim nächsten Scan neu gestartet.")
        if is_cancelled():
            return None
        score = info.get("score")
        if score is not None:
            sc = score.pov(my_color)
            if sc.is_mate():
                m = sc.mate()
                val = f"Matt in {m}" if m and m > 0 else f"Matt gegen dich in {abs(m or 0)}"
                bar = 1.0 if (m and m > 0) else -1.0
            else:
                cp = sc.score(mate_score=10000) or 0
                val = f"{cp / 100.0:+.2f}"
                bar = max(-1.0, min(1.0, cp / 800.0))
        else:
            val, bar = "?", 0.0
        line = pv[:10] if (move is not None and pv and pv[0] == move) else ([move] if move is not None else [])
        tmp, sans = board.copy(), []
        for mv in line:
            try:
                sans.append(tmp.san(mv))
                tmp.push(mv)
            except Exception:
                break
        pv_text = " ".join(sans)
        if move is not None and pv and pv[0] != move:
            alt, alt_sans = board.copy(), []
            for mv in pv[:6]:
                try:
                    alt_sans.append(alt.san(mv))
                    alt.push(mv)
                except Exception:
                    break
            pv_text += f"    (Engine-Hauptlinie: {' '.join(alt_sans)})"
        if move is not None:
            piece = board.piece_at(move.from_square)
            glyph = UNICODE_PIECES.get(piece.symbol(), "") if piece else ""
            who = "dich" if board.turn == my_color else "den Gegner"
            big = f"{glyph} {board.san(move)}".strip()
            cap = f"Bester Zug für {who} · {chess.square_name(move.from_square)} → {chess.square_name(move.to_square)}"
        else:
            big, cap = "—", "Kein Zug verfügbar"
        return dict(
            move=move, reply=reply, val=val, bar=bar, big=big, cap=cap, pv_text=pv_text,
            elo=settings.get("elo", "").split()[0], side_white=my_color == chess.WHITE,
        )