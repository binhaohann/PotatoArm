from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
from multiprocessing import shared_memory
import subprocess
import sys
from typing import Any

import numpy as np

STATUS_BYTES = 64  # [1 byte mode] + [63 bytes UTF-8 status text]
STATUS_IDLE = 0
STATUS_REC = 1
STATUS_PAUSED = 2
STATUS_RESET = 3

_STATUS_COLORS = {
    STATUS_IDLE: ("#2b2b2b", "#d0d0d0"),
    STATUS_REC: ("#b71c1c", "#ffffff"),
    STATUS_PAUSED: ("#d97706", "#ffffff"),
    STATUS_RESET: ("#1d4ed8", "#ffffff"),
}


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _find_mujoco_hwnd() -> int:
    """Find the visible main MuJoCo viewer window (ignoring tiny/hidden GLFW helper contexts)."""
    if sys.platform != "win32":
        return 0
    user32 = ctypes.windll.user32
    candidates: list[tuple[int, int]] = []

    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if "MuJoCo" in title and "HUD" not in title:
            rect = ctypes.wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w >= 300 and h >= 250:
                    candidates.append((w * h, hwnd))
        return True

    user32.EnumWindows(enum_proc(callback), 0)
    if not candidates:
        return 0
    candidates.sort(reverse=True)
    return candidates[0][1]


def _run_hud_subprocess(shm_name: str, height: int, width: int, meta_json: str) -> None:
    """Entry point executed inside the isolated HUD subprocess (Tkinter on its own main thread)."""
    _enable_dpi_awareness()

    import tkinter as tk
    from PIL import Image, ImageTk

    meta = json.loads(meta_json)
    joint_names: list[str] = meta["joint_names"]
    joint_ranges: list[list[float]] = meta["joint_ranges"]
    camera_names: list[str] = meta.get("camera_names", ["front"])
    n_joints = len(joint_names)
    n_cams = len(camera_names)

    one_rgb_nbytes = height * width * 3
    total_rgb_nbytes = n_cams * one_rgb_nbytes
    # Shared memory layout:
    #   [0..8)                           uint64 seq
    #   [8..8+STATUS_BYTES)              1 byte mode + 63 bytes UTF-8 status
    #   [8+STATUS_BYTES .. header_bytes) float64 * n_joints
    #   [header_bytes .. end)            uint8 * n_cams * H * W * 3
    status_off = 8
    qpos_off = status_off + STATUS_BYTES
    header_bytes = qpos_off + 8 * n_joints
    shm = shared_memory.SharedMemory(name=shm_name)

    user32 = ctypes.windll.user32
    root = tk.Tk()
    root.title("MuJoCo Camera HUD")
    root.overrideredirect(True)
    root.configure(bg="#1c1c1c")
    root.withdraw()

    frame = tk.Frame(root, bg="#1c1c1c", highlightbackground="#3a3a3a", highlightthickness=1)
    frame.pack(fill="both", expand=True)

    # Top status banner (shows episode count & REC / PAUSED / RESET / TELEOP state)
    status_label = tk.Label(
        frame,
        text="TELEOP",
        bg="#2b2b2b",
        fg="#d0d0d0",
        font=("Segoe UI", 9, "bold"),
        anchor="center",
        padx=6,
        pady=3,
    )
    status_label.pack(fill="x")

    cam_headers: list[tk.Label] = []
    img_labels: list[tk.Label] = []
    for cname in camera_names:
        hdr = tk.Label(
            frame,
            text=f"{cname.upper()} CAMERA",
            bg="#262626",
            fg="#dcdcdc",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            padx=6,
            pady=2,
        )
        hdr.pack(fill="x")
        cam_headers.append(hdr)
        lbl = tk.Label(frame, bg="#111111", bd=0)
        lbl.pack(padx=5, pady=(3, 4))
        img_labels.append(lbl)

    telemetry_frame = tk.Frame(frame, bg="#1c1c1c")
    telemetry_frame.pack(fill="x", padx=6, pady=(0, 6))

    bar_canvases: list[tk.Canvas] = []
    val_labels: list[tk.Label] = []
    for jname in joint_names:
        row = tk.Frame(telemetry_frame, bg="#1c1c1c")
        row.pack(fill="x", pady=1)
        tk.Label(
            row,
            text=jname.replace("dof_", ""),
            bg="#1c1c1c",
            fg="#b8b8b8",
            font=("Consolas", 8),
            width=8,
            anchor="w",
        ).pack(side="left")
        val = tk.Label(
            row,
            text="+0.00",
            bg="#1c1c1c",
            fg="#e6e6e6",
            font=("Consolas", 8),
            width=6,
            anchor="e",
        )
        val.pack(side="right")
        cvs = tk.Canvas(row, height=8, bg="#2c2c2c", highlightthickness=0)
        cvs.pack(side="left", fill="x", expand=True, padx=(3, 4))
        bar_canvases.append(cvs)
        val_labels.append(val)

    mj_hwnd = 0
    hud_hwnd = 0
    last_geom: tuple[int, int, int, int] | None = None
    last_seq = -1
    last_status_raw = b""
    visible = False
    is_topmost = False
    photo_refs: list[Any] = [None] * n_cams

    def tick() -> None:
        nonlocal mj_hwnd, hud_hwnd, last_geom, last_seq, last_status_raw, visible, is_topmost
        try:
            if mj_hwnd == 0 or not user32.IsWindow(mj_hwnd):
                mj_hwnd = _find_mujoco_hwnd()

            if mj_hwnd != 0 and user32.IsWindowVisible(mj_hwnd) and not user32.IsIconic(mj_hwnd):
                rect = ctypes.wintypes.RECT()
                if user32.GetWindowRect(mj_hwnd, ctypes.byref(rect)):
                    win_w = rect.right - rect.left
                    win_h = rect.bottom - rect.top

                    if win_w >= 300 and win_h >= 250:
                        root.update_idletasks()
                        hdr_h = status_label.winfo_reqheight() + sum(h.winfo_reqheight() for h in cam_headers)
                        extra_h = max(
                            hdr_h + telemetry_frame.winfo_reqheight() + n_cams * 8 + 14,
                            30 + n_cams * 26 + n_joints * 26 + 14,
                        )

                        max_hud_w = max(210, min(310, int(win_w * 0.23)))
                        avail_img_h = max(76 * n_cams, int(win_h * 0.72) - extra_h)
                        per_img_h = max(72, min(int((max_hud_w - 12) * height / width), avail_img_h // n_cams))
                        img_w = int(per_img_h * width / height)
                        img_h = per_img_h
                        hud_w = max(img_w + 12, max_hud_w)
                        hud_h = n_cams * img_h + extra_h

                        x = rect.right - hud_w - 10
                        y = rect.bottom - hud_h - 12
                        geom = (hud_w, hud_h, x, y)

                        if geom != last_geom:
                            root.geometry(f"{hud_w}x{hud_h}+{x}+{y}")
                            last_geom = geom

                        if not visible:
                            root.deiconify()
                            root.update_idletasks()
                            hud_hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
                            visible = True

                        fg = user32.GetForegroundWindow()
                        want_top = fg in (mj_hwnd, hud_hwnd)
                        if want_top != is_topmost:
                            root.attributes("-topmost", want_top)
                            is_topmost = want_top

                        # Always check status banner updates immediately
                        status_raw = bytes(shm.buf[status_off:qpos_off])
                        if status_raw != last_status_raw:
                            mode = status_raw[0]
                            stext = status_raw[1:].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                            if stext:
                                bg, fg_col = _STATUS_COLORS.get(mode, _STATUS_COLORS[STATUS_IDLE])
                                status_label.configure(text=stext, bg=bg, fg=fg_col)
                            last_status_raw = status_raw

                        seq = int(np.frombuffer(shm.buf[:8], dtype=np.uint64)[0])
                        if seq != last_seq and seq > 0:
                            qpos = np.frombuffer(shm.buf[qpos_off:header_bytes], dtype=np.float64).copy()
                            all_rgb = np.frombuffer(
                                shm.buf[header_bytes : header_bytes + total_rgb_nbytes], dtype=np.uint8
                            ).reshape((n_cams, height, width, 3))

                            for c_idx in range(n_cams):
                                pil_img = Image.fromarray(all_rgb[c_idx]).resize(
                                    (img_w, img_h), Image.Resampling.BILINEAR
                                )
                                tk_img = ImageTk.PhotoImage(pil_img)
                                photo_refs[c_idx] = tk_img
                                img_labels[c_idx].configure(image=tk_img)

                            for i in range(n_joints):
                                q = float(qpos[i])
                                val_labels[i].configure(text=f"{q:+.2f}")
                                cvs = bar_canvases[i]
                                cw = max(1, cvs.winfo_width())
                                lo, hi = joint_ranges[i]
                                frac = 0.0 if hi <= lo else max(0.0, min(1.0, (q - lo) / (hi - lo)))
                                cvs.delete("all")
                                cvs.create_rectangle(0, 0, int(cw * frac), 8, fill="#4ea1f3", width=0)

                            last_seq = seq
            else:
                if visible:
                    root.withdraw()
                    visible = False
                    is_topmost = False
        except Exception:
            pass

        root.after(45, tick)

    root.after(50, tick)
    try:
        root.mainloop()
    finally:
        shm.close()


class MuJoCoSidebarHUD:
    """Zero-lag subprocess HUD docked to MuJoCo's right-sidebar empty space.

    Displays a top status banner (episode count + REC/PAUSED/RESET/TELEOP),
    1 or multiple stacked camera views, and joint telemetry bars.
    """

    def __init__(
        self,
        joint_names: tuple[str, ...],
        joint_ranges: list[tuple[float, float]],
        height: int = 240,
        width: int = 320,
        camera_names: tuple[str, ...] = ("front",),
    ):
        self._joint_names = list(joint_names)
        self._joint_ranges = [[float(lo), float(hi)] for lo, hi in joint_ranges]
        self._camera_names = list(camera_names)
        self._n_cams = len(self._camera_names)
        self._height = height
        self._width = width
        self._n_joints = len(joint_names)
        self._status_off = 8
        self._qpos_off = self._status_off + STATUS_BYTES
        self._header_bytes = self._qpos_off + 8 * self._n_joints
        self._one_rgb_nbytes = height * width * 3
        self._total_rgb_nbytes = self._n_cams * self._one_rgb_nbytes
        self._seq = 0
        self._shm: shared_memory.SharedMemory | None = None
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        if sys.platform != "win32":
            return
        total_bytes = self._header_bytes + self._total_rgb_nbytes
        self._shm = shared_memory.SharedMemory(create=True, size=total_bytes)
        np.frombuffer(self._shm.buf[:8], dtype=np.uint64)[0] = 0
        self.set_status("TELEOP", STATUS_IDLE)

        meta_json = json.dumps(
            {
                "joint_names": self._joint_names,
                "joint_ranges": self._joint_ranges,
                "camera_names": self._camera_names,
            }
        )
        cmd = [
            sys.executable,
            "-m",
            "lerobot.robots.PotatoArm_Seed.mujoco_hud",
            self._shm.name,
            str(self._height),
            str(self._width),
            meta_json,
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(cmd, creationflags=creationflags)

    def set_status(self, text: str, mode: int = STATUS_IDLE) -> None:
        if self._shm is None:
            return
        try:
            encoded = text.encode("utf-8")[: STATUS_BYTES - 1]
            buf = bytes([mode & 0xFF]) + encoded + b"\x00" * (STATUS_BYTES - 1 - len(encoded))
            self._shm.buf[self._status_off : self._qpos_off] = buf
        except Exception:
            pass

    def update(self, rgb_or_list: np.ndarray | list[np.ndarray] | None, qpos: list[float]) -> None:
        if self._shm is None or rgb_or_list is None:
            return
        if self._proc is not None and self._proc.poll() is not None:
            return
        try:
            frames = [rgb_or_list] if isinstance(rgb_or_list, np.ndarray) else list(rgb_or_list)
            if len(frames) != self._n_cams:
                return
            np.frombuffer(self._shm.buf[self._qpos_off : self._header_bytes], dtype=np.float64)[:] = qpos
            offset = self._header_bytes
            for frame in frames:
                flat = np.ascontiguousarray(frame, dtype=np.uint8).ravel()
                if flat.nbytes != self._one_rgb_nbytes:
                    return
                self._shm.buf[offset : offset + self._one_rgb_nbytes] = flat.tobytes()
                offset += self._one_rgb_nbytes
            self._seq += 1
            np.frombuffer(self._shm.buf[:8], dtype=np.uint64)[0] = self._seq
        except Exception:
            pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None


if __name__ == "__main__":
    _run_hud_subprocess(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
