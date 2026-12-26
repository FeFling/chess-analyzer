# -*- coding: utf-8 -*-
"""Transparentes Win32- und Tkinter-Overlay für Zug- und Antwortpfeile."""
import os
import sys
import math
import ctypes
import traceback
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw

from vision import sq_to_img


class _Win32Layer:
    CLASS_NAME = "ChessAIAnalyzerOverlay"

    def __init__(self):
        from ctypes import wintypes as wt
        if sys.platform != "win32":
            raise OSError("nur Windows")
        self.wt = wt
        u = self.u = ctypes.WinDLL("user32", use_last_error=True)
        g = self.g = ctypes.WinDLL("gdi32", use_last_error=True)
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
            ]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 1)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [
                ("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte),
            ]

        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR),
            ]

        self.BITMAPINFO, self.BLENDFUNCTION = BITMAPINFO, BLENDFUNCTION
        u.DefWindowProcW.argtypes, u.DefWindowProcW.restype = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM], ctypes.c_ssize_t
        u.RegisterClassW.argtypes, u.RegisterClassW.restype = [ctypes.POINTER(WNDCLASSW)], wt.ATOM
        u.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
        ]
        u.CreateWindowExW.restype = wt.HWND
        u.ShowWindow.argtypes, u.ShowWindow.restype = [wt.HWND, ctypes.c_int], wt.BOOL
        u.DestroyWindow.argtypes, u.DestroyWindow.restype = [wt.HWND], wt.BOOL
        u.GetDC.argtypes, u.GetDC.restype = [wt.HWND], wt.HDC
        u.ReleaseDC.argtypes, u.ReleaseDC.restype = [wt.HWND, wt.HDC], ctypes.c_int
        u.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
        u.SetWindowPos.restype = wt.BOOL
        u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wt.HWND, wt.DWORD], wt.BOOL
        u.UpdateLayeredWindow.argtypes = [
            wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE), wt.HDC,
            ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(BLENDFUNCTION), wt.DWORD,
        ]
        u.UpdateLayeredWindow.restype = wt.BOOL
        g.CreateCompatibleDC.argtypes, g.CreateCompatibleDC.restype = [wt.HDC], wt.HDC
        g.CreateDIBSection.argtypes = [
            wt.HDC, ctypes.POINTER(BITMAPINFO), wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD,
        ]
        g.CreateDIBSection.restype = wt.HBITMAP
        g.SelectObject.argtypes, g.SelectObject.restype = [wt.HDC, wt.HGDIOBJ], wt.HGDIOBJ
        g.DeleteObject.argtypes, g.DeleteObject.restype = [wt.HGDIOBJ], wt.BOOL
        g.DeleteDC.argtypes, g.DeleteDC.restype = [wt.HDC], wt.BOOL
        k.GetModuleHandleW.argtypes, k.GetModuleHandleW.restype = [wt.LPCWSTR], wt.HMODULE

        self._proc = WNDPROC(lambda h, m, w, l: u.DefWindowProcW(h, m, w, l))
        hinst = k.GetModuleHandleW(None)
        wc = WNDCLASSW()
        wc.lpfnWndProc, wc.hInstance, wc.lpszClassName = self._proc, hinst, self.CLASS_NAME
        if not u.RegisterClassW(ctypes.byref(wc)) and ctypes.get_last_error() != 1410:
            raise OSError("RegisterClassW fehlgeschlagen")
        ex = 0x00080000 | 0x00000020 | 0x00000008 | 0x00000080 | 0x08000000
        self.hwnd = u.CreateWindowExW(ex, self.CLASS_NAME, "Chess AI Overlay", 0x80000000, 0, 0, 1, 1,
                                      None, None, hinst, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW fehlgeschlagen")
        self.excluded = bool(u.SetWindowDisplayAffinity(self.hwnd, 0x11))
        self.shown = False

    def update(self, bgra, x, y):
        wt, u, g = self.wt, self.u, self.g
        h, w = bgra.shape[:2]
        bgra = np.ascontiguousarray(bgra)
        hdc_screen = u.GetDC(None)
        hdc_mem = g.CreateCompatibleDC(hdc_screen)
        hbm = None
        ok = False
        try:
            bmi = self.BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(bmi.bmiHeader)
            bmi.bmiHeader.biWidth, bmi.bmiHeader.biHeight = w, -h
            bmi.bmiHeader.biPlanes, bmi.bmiHeader.biBitCount, bmi.bmiCompression = 1, 32, 0
            bits = ctypes.c_void_p()
            hbm = g.CreateDIBSection(hdc_screen, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbm or not bits.value:
                return False
            ctypes.memmove(bits.value, bgra.ctypes.data, w * h * 4)
            old = g.SelectObject(hdc_mem, hbm)
            if not self.shown:
                u.ShowWindow(self.hwnd, 4)
                self.shown = True
            dst, size, src = wt.POINT(int(x), int(y)), wt.SIZE(w, h), wt.POINT(0, 0)
            blend = self.BLENDFUNCTION(0, 0, 255, 1)
            ok = bool(u.UpdateLayeredWindow(self.hwnd, hdc_screen, ctypes.byref(dst), ctypes.byref(size),
                                            hdc_mem, ctypes.byref(src), 0, ctypes.byref(blend), 2))
            g.SelectObject(hdc_mem, old)
            u.SetWindowPos(self.hwnd, wt.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
        finally:
            if hbm:
                g.DeleteObject(hbm)
            g.DeleteDC(hdc_mem)
            u.ReleaseDC(None, hdc_screen)
        return ok

    def hide(self):
        if self.shown:
            self.u.ShowWindow(self.hwnd, 0)
            self.shown = False

    def destroy(self):
        try:
            self.u.DestroyWindow(self.hwnd)
        except Exception:
            pass


class BoardOverlay:
    KEY = "#010203"

    def __init__(self, root):
        self.root = root
        self.mode = None
        self.native = None
        self.win = self.cv = None
        self.excluded = False
        self.visible = False
        self._suspended = False
        self._key = None
        self._last_args = None
        self._prep = None

    @staticmethod
    def supported():
        return sys.platform == "win32" or bool(os.environ.get("CHESS_OVERLAY_FORCE"))

    @staticmethod
    def render(size, flipped, move, reply=None):
        SS = 3
        S = (size / 8.0) * SS
        W = int(size) * SS

        def ctr(s):
            r, c = sq_to_img(s, flipped)
            return (c + 0.5) * S, (r + 0.5) * S

        pts = [ctr(move.from_square), ctr(move.to_square)]
        if reply is not None:
            pts += [ctr(reply.from_square), ctr(reply.to_square)]
        pad = S * 0.8
        x0 = max(0, int((min(p[0] for p in pts) - pad) // SS) * SS)
        y0 = max(0, int((min(p[1] for p in pts) - pad) // SS) * SS)
        x1 = min(W, int(-(-(max(p[0] for p in pts) + pad) // SS)) * SS)
        y1 = min(W, int(-(-(max(p[1] for p in pts) + pad) // SS)) * SS)
        rw, rh = x1 - x0, y1 - y0
        layer = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))

        def sh(p):
            return p[0] - x0, p[1] - y0

        def arrow(a, b, shaft_hw, head_hw, head_len, fill, outline, ow):
            (ax, ay), (bx, by) = sh(ctr(a)), sh(ctr(b))
            L = math.hypot(bx - ax, by - ay) or 1.0
            ux, uy = (bx - ax) / L, (by - ay) / L
            nx, ny = -uy, ux
            sx, sy = ax + ux * S * 0.20, ay + uy * S * 0.20
            tx, ty = bx - ux * S * 0.05, by - uy * S * 0.05
            hl = min(head_len, 0.7 * math.hypot(tx - sx, ty - sy))
            mx, my = tx - ux * hl, ty - uy * hl
            poly = [
                (sx + nx * shaft_hw, sy + ny * shaft_hw), (mx + nx * shaft_hw, my + ny * shaft_hw),
                (mx + nx * head_hw, my + ny * head_hw), (tx, ty),
                (mx - nx * head_hw, my - ny * head_hw), (mx - nx * shaft_hw, my - ny * shaft_hw),
                (sx - nx * shaft_hw, sy - ny * shaft_hw),
            ]
            out = []
            for col, grow in ((outline, ow), (fill, 0)):
                m = Image.new("L", (rw, rh), 0)
                d = ImageDraw.Draw(m)
                d.polygon(poly, fill=255)
                d.ellipse([sx - shaft_hw, sy - shaft_hw, sx + shaft_hw, sy + shaft_hw], fill=255)
                if grow:
                    d.line(poly + [poly[0]], fill=255, width=int(2 * grow), joint="curve")
                    d.ellipse([sx - shaft_hw - grow, sy - shaft_hw - grow, sx + shaft_hw + grow, sy + shaft_hw + grow], fill=255)
                    for px, py in poly:
                        d.ellipse([px - grow, py - grow, px + grow, py + grow], fill=255)
                lay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
                lay.paste(Image.new("RGBA", (rw, rh), col), (0, 0), m)
                out.append(lay)
            return Image.alpha_composite(out[0], out[1])

        dr = ImageDraw.Draw(layer)
        for s, alpha, border in ((move.from_square, 70, False), (move.to_square, 105, True)):
            r, c = sq_to_img(s, flipped)
            box = [c * S - x0, r * S - y0, (c + 1) * S - x0 - 1, (r + 1) * S - y0 - 1]
            dr.rectangle(box, fill=(46, 204, 113, alpha))
            if border:
                dr.rectangle(box, outline=(30, 190, 95, 235), width=max(2, int(S * 0.045)))
        if reply is not None:
            layer = Image.alpha_composite(layer, arrow(reply.from_square, reply.to_square, S * 0.050, S * 0.150, S * 0.26,
                                                       (255, 160, 30, 225), (84, 46, 0, 225), S * 0.016))
        layer = Image.alpha_composite(layer, arrow(move.from_square, move.to_square, S * 0.085, S * 0.215, S * 0.36,
                                                   (36, 218, 102, 238), (5, 66, 28, 240), S * 0.022))
        a = np.asarray(layer, dtype=np.float32)
        a[..., :3] *= a[..., 3:4] / 255.0
        small = a.reshape(rh // SS, SS, rw // SS, SS, 4).mean(axis=(1, 3))
        out = np.zeros((int(size), int(size), 4), np.uint8)
        px0, py0 = x0 // SS, y0 // SS
        bgra = np.empty(small.shape, np.uint8)
        bgra[..., 0] = np.clip(small[..., 2] + 0.5, 0, 255)
        bgra[..., 1] = np.clip(small[..., 1] + 0.5, 0, 255)
        bgra[..., 2] = np.clip(small[..., 0] + 0.5, 0, 255)
        bgra[..., 3] = np.clip(small[..., 3] + 0.5, 0, 255)
        out[py0: py0 + small.shape[0], px0: px0 + small.shape[1]] = bgra
        return out

    def prepare(self, size, flipped, move, reply):
        if sys.platform != "win32":
            return
        try:
            key = (int(size), flipped, move.uci(), reply.uci() if reply else None)
            self._prep = (key, self.render(int(size), flipped, move, reply))
        except Exception:
            self._prep = None

    def _init_mode(self):
        if sys.platform == "win32":
            try:
                self.native = _Win32Layer()
                self.excluded = self.native.excluded
                self.mode = "native"
                return
            except Exception:
                traceback.print_exc()
                self.native = None
        self.mode = "tk"

    def _tk_create(self):
        win = tk.Toplevel(self.root)
        win.withdraw()
        win.overrideredirect(True)
        win.configure(bg=self.KEY)
        for attr, val in (("-topmost", True), ("-transparentcolor", self.KEY)):
            try:
                win.attributes(attr, val)
            except tk.TclError:
                pass
        self.cv = tk.Canvas(win, bg=self.KEY, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True)
        self.win = win
        if sys.platform == "win32":
            try:
                from ctypes import wintypes as wt
                u = ctypes.windll.user32
                u.GetAncestor.argtypes, u.GetAncestor.restype = [wt.HWND, ctypes.c_uint], wt.HWND
                u.GetWindowLongW.argtypes, u.GetWindowLongW.restype = [wt.HWND, ctypes.c_int], ctypes.c_long
                u.SetWindowLongW.argtypes, u.SetWindowLongW.restype = [wt.HWND, ctypes.c_int, ctypes.c_long], ctypes.c_long
                u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wt.HWND, wt.DWORD], wt.BOOL
                win.deiconify()
                win.update_idletasks()
                hwnd = u.GetAncestor(win.winfo_id(), 2) or win.winfo_id()
                ex = u.GetWindowLongW(hwnd, -20)
                u.SetWindowLongW(hwnd, -20, ex | 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000)
                self.excluded = bool(u.SetWindowDisplayAffinity(hwnd, 0x11))
            except Exception:
                traceback.print_exc()

    def show(self, rect, flipped, move, reply=None):
        key = (rect, flipped, move.uci(), reply.uci() if reply else None)
        self._last_args = (rect, flipped, move, reply)
        if self.visible and key == self._key:
            return
        if self.mode is None:
            self._init_mode()
        x, y, w, h = rect
        if self.mode == "native":
            try:
                pk = (int(w), flipped, move.uci(), reply.uci() if reply else None)
                prep = self._prep
                img = prep[1] if prep and prep[0] == pk else self.render(w, flipped, move, reply)
                ok = self.native.update(img, x, y)
            except Exception:
                traceback.print_exc()
                ok = False
            if not ok:
                self.native.destroy()
                self.native, self.mode = None, "tk"
            else:
                self.visible, self._suspended, self._key = True, False, key
                return
        if self.win is None:
            self._tk_create()
        self.win.geometry(f"{w}x{h}+{x}+{y}")
        self.win.deiconify()
        self.visible, self._suspended, self._key = True, False, key
        self._tk_draw(w, flipped, move, reply)
        try:
            self.win.attributes("-topmost", True)
            self.win.lift()
        except tk.TclError:
            pass

    def _tk_draw(self, size, flipped, move, reply):
        cv, sq = self.cv, size / 8.0
        cv.delete("all")

        def center(s):
            r, c = sq_to_img(s, flipped)
            return (c + 0.5) * sq, (r + 0.5) * sq

        def arrow(a, b, color, width, outline):
            x1, y1 = center(a)
            x2, y2 = center(b)
            L = math.hypot(x2 - x1, y2 - y1) or 1.0
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            sx, sy = x1 + ux * sq * 0.25, y1 + uy * sq * 0.25
            ex, ey = x2 - ux * sq * 0.08, y2 - uy * sq * 0.08
            for col, wd, g in ((outline, width + sq * 0.07, sq * 0.04), (color, width, 0)):
                cv.create_line(sx, sy, ex, ey, fill=col, width=wd, arrow=tk.LAST, capstyle=tk.ROUND,
                               arrowshape=(sq * 0.34 + g, sq * 0.40 + g, sq * 0.19 + g))

        for s in (move.from_square, move.to_square):
            r, c = sq_to_img(s, flipped)
            cv.create_rectangle(c * sq + 3, r * sq + 3, (c + 1) * sq - 3, (r + 1) * sq - 3, outline="#1ed760", width=4)
        if reply is not None:
            arrow(reply.from_square, reply.to_square, "#ff9f1a", sq * 0.09, "#3a2200")
        arrow(move.from_square, move.to_square, "#1ed760", sq * 0.17, "#06210f")

    def hide(self):
        if self.visible:
            if self.mode == "native" and self.native:
                self.native.hide()
            elif self.win is not None:
                self.win.withdraw()
        self.visible = self._suspended = False
        self._key = None

    def hide_temp(self):
        if self.visible and not self._suspended:
            if self.mode == "native" and self.native:
                self.native.hide()
            elif self.win is not None:
                self.win.withdraw()
            self._suspended = True

    def show_temp(self):
        if self.visible and self._suspended and self._last_args:
            self._suspended = False
            self._key, self.visible = None, False
            self.show(*self._last_args)

    def destroy(self):
        try:
            if self.mode == "native" and self.native:
                self.native.destroy()
            elif self.win is not None:
                self.win.destroy()
        except Exception:
            pass