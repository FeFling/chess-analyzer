# -*- coding: utf-8 -*-
"""Stellungsrekonstruktion ohne Vorwissen, Zugverfolgung und Sitzungs-Zustandsautomat."""
import time
import numpy as np
import chess

from vision import SQ_TO_CELL, SYMS, SYM_IDX

START_COUNTS = {"Q": 1, "R": 2, "B": 2, "N": 2}


def _alt_symbol(sq, scores, order, cur_sym, banned=""):
    for j in order[sq]:
        s = SYMS[j]
        if s == cur_sym or s in banned or s.isupper() != cur_sym.isupper() or s in "Kk":
            continue
        if s in "Pp" and chess.square_rank(sq) in (0, 7):
            continue
        return s
    return None


def free_position(obs, flipped):
    """Figurenverteilung (dict Feld -> Symbol) aus einer Beobachtung, mit Plausibilitäts-Reparatur."""
    idx = SQ_TO_CELL[flipped]
    scores = obs.scores[idx]
    occ = obs.occ[idx] >= 0.5
    order = np.argsort(-scores, axis=1)
    pos = {sq: SYMS[order[sq, 0]] for sq in range(64) if occ[sq]}

    for sq, s in list(pos.items()):
        if s in "Pp" and chess.square_rank(sq) in (0, 7):
            alt = _alt_symbol(sq, scores, order, s)
            if alt:
                pos[sq] = alt
            else:
                del pos[sq]

    for ksym in ("K", "k"):
        sqs = [sq for sq, s in pos.items() if s == ksym]
        if len(sqs) > 1:
            keep = max(sqs, key=lambda q: scores[q, SYM_IDX[ksym]])
            for sq in sqs:
                if sq != keep:
                    alt = _alt_symbol(sq, scores, order, ksym)
                    if alt:
                        pos[sq] = alt
                    else:
                        del pos[sq]
        elif not sqs:
            cands = [sq for sq, s in pos.items() if s.isupper() == ksym.isupper()]
            if cands:
                best = max(cands, key=lambda q: scores[q, SYM_IDX[ksym]] - scores[q, SYM_IDX[pos[q]]])
                pos[best] = ksym

    for white in (True, False):
        for _ in range(24):
            mine = {sq: s for sq, s in pos.items() if s.isupper() == white}
            cnt = {}
            for s in mine.values():
                cnt[s.upper()] = cnt.get(s.upper(), 0) + 1
            pawns = cnt.get("P", 0)
            extras = sum(max(0, cnt.get(k, 0) - v) for k, v in START_COUNTS.items())
            if len(mine) > 16:
                over = [sq for sq, s in mine.items() if s.upper() != "K"]
            elif pawns > 8:
                over = [sq for sq, s in mine.items() if s.upper() == "P"]
            elif pawns + extras > 8:
                over = [sq for sq, s in mine.items()
                        if s.upper() in START_COUNTS and cnt[s.upper()] > START_COUNTS[s.upper()]]
            else:
                break
            sq = min(over, key=lambda q: scores[q, SYM_IDX[pos[q]]])
            if len(mine) > 16:
                del pos[sq]
            else:
                alt = _alt_symbol(sq, scores, order, pos[sq], banned="Pp" if pawns > 8 else "")
                if alt:
                    pos[sq] = alt
                else:
                    del pos[sq]
    return pos


def orientation_score(pos):
    sc = 0.0
    for sq, s in pos.items():
        w = (3.5 - chess.square_rank(sq)) / 3.5
        sc += w * (2.0 if s.upper() == "K" else 1.0) * (1 if s.isupper() else -1)
    return sc


def position_to_board(pos, prefer_turn):
    b = chess.Board(None)
    for sq, s in pos.items():
        b.set_piece_at(sq, chess.Piece.from_symbol(s))
    rights = 0
    if b.piece_at(chess.E1) == chess.Piece(chess.KING, True):
        if b.piece_at(chess.H1) == chess.Piece(chess.ROOK, True):
            rights |= chess.BB_H1
        if b.piece_at(chess.A1) == chess.Piece(chess.ROOK, True):
            rights |= chess.BB_A1
    if b.piece_at(chess.E8) == chess.Piece(chess.KING, False):
        if b.piece_at(chess.H8) == chess.Piece(chess.ROOK, False):
            rights |= chess.BB_H8
        if b.piece_at(chess.A8) == chess.Piece(chess.ROOK, False):
            rights |= chess.BB_A8
    b.castling_rights = rights
    for turn in (prefer_turn, not prefer_turn):
        b.turn = turn
        if b.is_valid():
            return b, turn == prefer_turn
    return None, False


class Decision:
    __slots__ = ("kind", "undo", "moves", "gain", "margin", "mismatch", "flipped", "key")

    def __init__(self, kind, undo=0, moves=(), gain=0.0, margin=0.0, mismatch=0, flipped=None):
        self.kind, self.undo, self.moves = kind, undo, list(moves)
        self.gain, self.margin, self.mismatch, self.flipped = gain, margin, mismatch, flipped
        self.key = (kind, undo, tuple(m.uci() for m in self.moves), flipped)


class GameTracker:
    EPS = 0.03
    TAU_GAIN = 3.0
    TAU_MARGIN = 1.2
    PLY_PENALTY = 0.8
    NEWGAME_PENALTY = 3.0

    def __init__(self):
        self.board = None
        self.flipped = False
        self.turn_uncertain = False

    @property
    def synced(self):
        return self.board is not None

    def start_new(self, flipped):
        self.board = chess.Board()
        self.flipped = bool(flipped)
        self.turn_uncertain = False

    def set_board(self, board, flipped, turn_uncertain=False):
        self.board = board
        self.flipped = bool(flipped)
        self.turn_uncertain = turn_uncertain

    def _ll(self, obs, flipped):
        idx = SQ_TO_CELL[flipped]
        occ, pw = obs.occ[idx], obs.pwhite[idx]
        p = np.stack([1.0 - occ, occ * pw, occ * (1.0 - pw)], axis=1)
        return np.log(np.clip(p, self.EPS, 1.0))

    @staticmethod
    def _state(board):
        st = np.zeros(64, np.int8)
        for sq in chess.scan_forward(board.occupied_co[chess.WHITE]):
            st[sq] = 1
        for sq in chess.scan_forward(board.occupied_co[chess.BLACK]):
            st[sq] = 2
        return st

    @staticmethod
    def _delta(LL, cur, cw, cb, w, b):
        d = 0.0
        for sq in chess.scan_forward((cw ^ w) | (cb ^ b)):
            new = 1 if (w >> sq) & 1 else (2 if (b >> sq) & 1 else 0)
            d += LL[sq, new] - LL[sq, cur[sq]]
        return d

    def infer(self, obs, fixed_orientation=None):
        board = self.board
        LL = self._ll(obs, self.flipped)
        cur = self._state(board)
        mismatch = int((LL.argmax(axis=1) != cur).sum())
        if mismatch == 0:
            return Decision("same")
        cw, cb = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
        cands, seen = [], set()

        def add(score, kind, undo, moves, flipped, w, b):
            key = (kind, w, b, flipped)
            if key not in seen:
                seen.add(key)
                cands.append((score, kind, undo, list(moves), flipped, (w, b)))

        pen = self.PLY_PENALTY
        bases = [(0, board.copy(), [])]
        if self.turn_uncertain:
            alt = board.copy(stack=False)
            alt.push(chess.Move.null())
            bases.append((0, alt, [chess.Move.null()]))
        for undo, bd, pre in bases:
            for mv1 in list(bd.legal_moves):
                bd.push(mv1)
                w, b = bd.occupied_co[chess.WHITE], bd.occupied_co[chess.BLACK]
                add(self._delta(LL, cur, cw, cb, w, b) - pen, "moves", undo, pre + [mv1], None, w, b)
                for mv2 in list(bd.legal_moves):
                    bd.push(mv2)
                    w2, b2 = bd.occupied_co[chess.WHITE], bd.occupied_co[chess.BLACK]
                    add(self._delta(LL, cur, cw, cb, w2, b2) - 2 * pen, "moves", undo, pre + [mv1, mv2], None, w2, b2)
                    bd.pop()
                bd.pop()
        wk = board.copy()
        for k in (1, 2):
            if not wk.move_stack:
                break
            wk.pop()
            w, b = wk.occupied_co[chess.WHITE], wk.occupied_co[chess.BLACK]
            add(self._delta(LL, cur, cw, cb, w, b) - pen * k, "moves", k, [], None, w, b)
            if k == 1:
                for mv in list(wk.legal_moves):
                    wk.push(mv)
                    w2, b2 = wk.occupied_co[chess.WHITE], wk.occupied_co[chess.BLACK]
                    add(self._delta(LL, cur, cw, cb, w2, b2) - 2 * pen, "moves", 1, [mv], None, w2, b2)
                    wk.pop()
        init = chess.Board()
        iw, ib = init.occupied_co[chess.WHITE], init.occupied_co[chess.BLACK]
        s_cur = float(LL[np.arange(64), cur].sum())
        for fl in ((self.flipped, not self.flipped) if fixed_orientation is None else (fixed_orientation,)):
            LLf = LL if fl == self.flipped else self._ll(obs, fl)
            s_init = float(LLf[np.arange(64), self._state(init)].sum())
            add(s_init - s_cur - self.NEWGAME_PENALTY, "newgame", 0, [], fl, iw, ib)

        cands.sort(key=lambda c: -c[0])
        best = cands[0]
        second = next((c for c in cands[1:] if c[5] != best[5] or c[4] != best[4]), None)
        margin = best[0] - (second[0] if second else -99.0)
        if best[0] >= self.TAU_GAIN and margin >= self.TAU_MARGIN:
            return Decision(best[1], best[2], best[3], best[0], margin, mismatch, best[4])
        return Decision("unclear", gain=best[0], margin=margin, mismatch=mismatch)

    def apply(self, dec, obs):
        if dec.kind == "newgame":
            self.start_new(dec.flipped)
            return []
        sans = []
        for _ in range(dec.undo):
            self.board.pop()
        for mv in dec.moves:
            if mv.promotion:
                mv = self._pick_promotion(mv, obs)
            if mv != chess.Move.null():
                sans.append(self.board.san(mv))
            self.board.push(mv)
        self.turn_uncertain = False
        return sans

    def _pick_promotion(self, mv, obs):
        color = self.board.turn
        cell = SQ_TO_CELL[self.flipped][mv.to_square]
        best, best_s = chess.QUEEN, -9.0
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            sym = chess.Piece(pt, color).symbol()
            s = float(obs.scores[cell, SYM_IDX[sym]])
            if s > best_s + (0.08 if best != chess.QUEEN else 0.0):
                best, best_s = pt, s
        return chess.Move(mv.from_square, mv.to_square, promotion=best)


class Session:
    CONFIRM = 2
    CONFIRM_SECS = 0.10
    LOST_AFTER = 4

    def __init__(self, vision):
        self.vision = vision
        self.tracker = GameTracker()
        self._pend_key = self._sync_key = None
        self._pend_n = self._lost_n = self._sync_n = 0
        self._pend_t0 = 0.0

    def reset(self):
        self.tracker = GameTracker()
        self._pend_key = self._sync_key = None
        self._pend_n = self._lost_n = self._sync_n = 0
        self._pend_t0 = 0.0

    def start_new(self, flipped):
        self.reset()
        self.tracker.start_new(flipped)

    def _try_sync(self, obs, orientation_mode, hint_flipped):
        options = [False] if orientation_mode == "white" else [True] if orientation_mode == "black" else [hint_flipped, not hint_flipped]
        best = None
        for fl in options:
            pos = free_position(obs, fl)
            bd, certain = position_to_board(pos, chess.BLACK if fl else chess.WHITE)
            if bd is None:
                continue
            score = 3.0 + 0.05 * orientation_score(pos) - (0.5 if fl != options[0] else 0.0)
            if best is None or score > best[0]:
                best = (score, bd, fl, certain)
        return None if best is None else (best[1], best[2], best[3])

    def step(self, obs, orientation_mode="auto"):
        tr = self.tracker
        if not tr.synced:
            return self._sync_step(obs, orientation_mode)
        fixed = None if orientation_mode == "auto" else (orientation_mode == "black")
        dec = tr.infer(obs, fixed_orientation=fixed)
        if dec.kind == "same":
            self._pend_key = None
            self._pend_n = self._lost_n = 0
            return dict(kind="same")
        if dec.kind in ("moves", "newgame"):
            self._lost_n = 0
            now = time.monotonic()
            if dec.key == self._pend_key:
                self._pend_n += 1
            else:
                self._pend_key, self._pend_n, self._pend_t0 = dec.key, 1, now
            if self._pend_n >= self.CONFIRM and now - self._pend_t0 >= self.CONFIRM_SECS:
                self._pend_key, self._pend_n = None, 0
                return dict(kind="newgame" if dec.kind == "newgame" else "moved", sans=tr.apply(dec, obs), decision=dec)
            return dict(kind="pending", decision=dec)
        self._pend_key, self._pend_n = None, 0
        if dec.mismatch >= 3:
            self._lost_n += 1
            if self._lost_n >= self.LOST_AFTER:
                return self._sync_step(obs, orientation_mode)
            return dict(kind="unclear", decision=dec)
        self._lost_n = 0
        return dict(kind="same", soft=True)

    def _sync_step(self, obs, orientation_mode):
        res = self._try_sync(obs, orientation_mode, self.tracker.flipped)
        if res is None:
            return dict(kind="unsynced")
        bd, fl, _ = res
        key = (bd.board_fen(), fl)
        if key == self._sync_key:
            self._sync_n += 1
        else:
            self._sync_key, self._sync_n = key, 1
        if self._sync_n >= self.CONFIRM:
            self._sync_key = None
            self._sync_n = self._lost_n = 0
            self.tracker.set_board(bd, fl, turn_uncertain=True)
            return dict(kind="resynced", sans=[])
        return dict(kind="syncing")