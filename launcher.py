#!/usr/bin/env python3
"""
GUI launcher for video-caption.
Pick folders, select videos, configure options, run.
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".m4v", ".webm", ".flv", ".ts", ".mts"}
SCRIPT_DIR = Path(__file__).parent
CAPTION_SCRIPT = SCRIPT_DIR / "caption.py"


def find_videos(folder: str) -> list[Path]:
    return sorted(
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in VIDEO_EXTENSIONS
    )


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Video Caption Launcher")
        self.geometry("900x640")
        self.configure(bg="#0a0a0f")
        self.resizable(True, True)

        self._folders: list[str] = []
        self._videos: list[Path] = []
        self._running = False

        self._build_ui()

    def _build_ui(self):
        DARK_BG = "#0a0a0f"
        PANEL_BG = "#12131a"
        BORDER = "#1e2030"
        FG = "#c8ccd4"
        ACCENT = "#4a6fa5"
        BTN_BG = "#1e2236"
        BTN_ACTIVE = "#2a3050"
        FONT = ("Consolas", 10)
        FONT_SM = ("Consolas", 9)
        FONT_H = ("Consolas", 11, "bold")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=DARK_BG)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("TLabel", background=DARK_BG, foreground=FG, font=FONT)
        style.configure("Panel.TLabel", background=PANEL_BG, foreground=FG, font=FONT)
        style.configure("Head.TLabel", background=DARK_BG, foreground=FG, font=FONT_H)
        style.configure("TCheckbutton", background=DARK_BG, foreground=FG, font=FONT)
        style.configure("TEntry", fieldbackground=PANEL_BG, foreground=FG, insertcolor=FG)
        style.configure("Treeview", background=PANEL_BG, foreground=FG,
                         fieldbackground=PANEL_BG, font=FONT_SM, rowheight=22)
        style.configure("Treeview.Heading", background=BORDER, foreground=FG,
                         font=FONT_SM, relief="flat")
        style.map("Treeview", background=[("selected", ACCENT)])
        style.configure("TScrollbar", background=BORDER, troughcolor=DARK_BG, arrowcolor=FG)

        def btn(parent, text, cmd, width=None):
            b = tk.Button(parent, text=text, command=cmd,
                          bg=BTN_BG, fg=FG, activebackground=BTN_ACTIVE,
                          activeforeground=FG, relief="flat", font=FONT,
                          padx=10, pady=4, cursor="hand2",
                          width=width)
            return b

        root = ttk.Frame(self, padding=16)
        root.pack(fill="both", expand=True)

        # ── Title ──────────────────────────────────────────────────────────
        ttk.Label(root, text="Video Caption Launcher", style="Head.TLabel").pack(anchor="w", pady=(0, 12))

        # ── Top row: folders + videos ──────────────────────────────────────
        top = ttk.Frame(root)
        top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=1, minsize=260)
        top.columnconfigure(1, weight=3)
        top.rowconfigure(0, weight=1)

        # Left: folder list
        left = ttk.Frame(top, style="Panel.TFrame", padding=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        ttk.Label(left, text="FOLDERS", style="Panel.TLabel",
                  font=("Consolas", 9), foreground="#556").grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.folder_list = tk.Listbox(left, bg=PANEL_BG, fg=FG, selectbackground=ACCENT,
                                       font=FONT_SM, relief="flat", bd=0,
                                       highlightthickness=1, highlightbackground=BORDER)
        self.folder_list.grid(row=1, column=0, sticky="nsew")

        fb = ttk.Frame(left)
        fb.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        btn(fb, "+ Add Folder", self._add_folder).pack(side="left", padx=(0, 4))
        btn(fb, "Remove", self._remove_folder).pack(side="left")

        # Right: video list
        right = ttk.Frame(top, style="Panel.TFrame", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        hdr = ttk.Frame(right, style="Panel.TFrame")
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.video_count_label = ttk.Label(hdr, text="VIDEOS", style="Panel.TLabel",
                                            font=("Consolas", 9), foreground="#556")
        self.video_count_label.pack(side="left")
        btn(hdr, "Select All", self._select_all).pack(side="right", padx=(4, 0))
        btn(hdr, "Deselect All", self._deselect_all).pack(side="right")

        cols = ("path", "size", "status")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", selectmode="extended")
        self.tree.heading("path", text="File")
        self.tree.heading("size", text="Size")
        self.tree.heading("status", text="Status")
        self.tree.column("path", width=480, stretch=True)
        self.tree.column("size", width=70, anchor="e", stretch=False)
        self.tree.column("status", width=90, anchor="center", stretch=False)
        self.tree.grid(row=1, column=0, sticky="nsew")

        vsb = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        vsb.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=vsb.set)

        # ── Options row ────────────────────────────────────────────────────
        opts = ttk.Frame(root, style="Panel.TFrame", padding=10)
        opts.pack(fill="x", pady=(10, 0))

        def lbl(text):
            return ttk.Label(opts, text=text, style="Panel.TLabel")

        lbl("Model:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.model_var = tk.StringVar(value="qwen3-vl:32b")
        e = tk.Entry(opts, textvariable=self.model_var, bg="#1a1b24", fg=FG,
                     insertbackground=FG, font=FONT, relief="flat", bd=4, width=22)
        e.grid(row=0, column=1, sticky="w", padx=(0, 16))

        lbl("FPS:").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self.fps_var = tk.StringVar(value="2")
        tk.Entry(opts, textvariable=self.fps_var, bg="#1a1b24", fg=FG,
                 insertbackground=FG, font=FONT, relief="flat", bd=4, width=5
                 ).grid(row=0, column=3, sticky="w", padx=(0, 16))

        lbl("Whisper:").grid(row=0, column=4, sticky="w", padx=(0, 4))
        self.whisper_var = tk.StringVar(value="base")
        whisper_opts = ["tiny", "base", "small", "medium", "large-v3"]
        ttk.Combobox(opts, textvariable=self.whisper_var, values=whisper_opts,
                     width=10, state="readonly").grid(row=0, column=5, padx=(0, 16))

        self.skip_audio_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opts, text="Skip audio", variable=self.skip_audio_var,
                       bg=PANEL_BG, fg=FG, selectcolor="#2a2d3a",
                       activebackground=PANEL_BG, font=FONT
                       ).grid(row=0, column=6, padx=(0, 16))

        self.serve_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Open web UI", variable=self.serve_var,
                       bg=PANEL_BG, fg=FG, selectcolor="#2a2d3a",
                       activebackground=PANEL_BG, font=FONT
                       ).grid(row=0, column=7)

        # ── Log + Run row ──────────────────────────────────────────────────
        log_frame = ttk.Frame(root, style="Panel.TFrame", padding=8)
        log_frame.pack(fill="both", expand=False, pady=(10, 0))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log = tk.Text(log_frame, height=7, bg="#0d0e14", fg="#7a8a9a",
                           font=("Consolas", 9), relief="flat", bd=0,
                           state="disabled", wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")
        lsb = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        lsb.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=lsb.set)

        btm = ttk.Frame(root)
        btm.pack(fill="x", pady=(10, 0))
        self.run_btn = btn(btm, "Run Selected Videos", self._run, width=22)
        self.run_btn.pack(side="right", padx=(6, 0))
        self.index_btn = btn(btm, "Index & Search Library", self._open_library, width=22)
        self.index_btn.pack(side="right")
        self.status_label = ttk.Label(btm, text="Ready", foreground="#556", font=FONT_SM)
        self.status_label.pack(side="left")

    # ── Folder management ──────────────────────────────────────────────────

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Select folder to scan",
                                         initialdir="E:\\")
        if not folder or folder in self._folders:
            return
        self._folders.append(folder)
        self.folder_list.insert("end", folder)
        self._refresh_videos()

    def _remove_folder(self):
        sel = self.folder_list.curselection()
        if not sel:
            return
        for i in reversed(sel):
            self._folders.pop(i)
            self.folder_list.delete(i)
        self._refresh_videos()

    def _refresh_videos(self):
        self._videos.clear()
        self.tree.delete(*self.tree.get_children())
        for folder in self._folders:
            for v in find_videos(folder):
                self._videos.append(v)
                size_mb = v.stat().st_size / (1024 * 1024)
                size_str = f"{size_mb:.0f} MB" if size_mb >= 1 else f"{v.stat().st_size // 1024} KB"
                self.tree.insert("", "end", iid=str(v),
                                 values=(str(v), size_str, "—"),
                                 tags=("pending",))
        self.tree.tag_configure("pending", foreground="#c8ccd4")
        self.tree.tag_configure("done", foreground="#4a9a5a")
        self.tree.tag_configure("error", foreground="#c0504a")
        self.tree.tag_configure("running", foreground="#d4a94a")
        count = len(self._videos)
        self.video_count_label.configure(
            text=f"VIDEOS  ({count} found)" if count else "VIDEOS"
        )
        self._select_all()

    # ── Selection helpers ──────────────────────────────────────────────────

    def _select_all(self):
        self.tree.selection_set(self.tree.get_children())

    def _deselect_all(self):
        self.tree.selection_remove(self.tree.get_children())

    # ── Logging ───────────────────────────────────────────────────────────

    def _log(self, msg: str):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    # ── Run ───────────────────────────────────────────────────────────────

    def _run(self):
        if self._running:
            return
        selected = [Path(iid) for iid in self.tree.selection()]
        if not selected:
            messagebox.showwarning("No videos selected", "Select at least one video.")
            return
        self._running = True
        self.run_btn.configure(state="disabled")
        threading.Thread(target=self._run_worker, args=(selected,), daemon=True).start()

    def _run_worker(self, videos: list[Path]):
        model = self.model_var.get().strip()
        fps = self.fps_var.get().strip()
        whisper = self.whisper_var.get().strip()
        skip_audio = self.skip_audio_var.get()
        serve = self.serve_var.get()

        for i, video in enumerate(videos):
            self._set_status(str(video), "running")
            self._log(f"[{i+1}/{len(videos)}] {video.name}")
            self.status_label.configure(text=f"{i+1}/{len(videos)}: {video.name[:50]}")

            cmd = [
                sys.executable, str(CAPTION_SCRIPT),
                str(video),
                "--vision-model", model,
                "--fps", fps,
                "--whisper-model", whisper,
            ]
            if skip_audio:
                cmd.append("--skip-audio")
            if serve and i == len(videos) - 1:
                cmd.append("--serve")

            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace"
                )
                for line in proc.stdout:
                    self._log("  " + line.rstrip())
                proc.wait()
                if proc.returncode == 0:
                    self._set_status(str(video), "done")
                    self._log(f"  Done.\n")
                else:
                    self._set_status(str(video), "error")
                    self._log(f"  Exit code {proc.returncode}\n")
            except Exception as ex:
                self._set_status(str(video), "error")
                self._log(f"  ERROR: {ex}\n")

        self.status_label.configure(text=f"Finished {len(videos)} video(s).")
        self._running = False
        self.run_btn.configure(state="normal")

    def _open_library(self):
        if not self._folders:
            messagebox.showwarning("No folders", "Add at least one folder first so the indexer knows where to scan.")
            return
        self._log("Indexing captions and opening search library...")
        self.index_btn.configure(state="disabled")
        def worker():
            for folder in self._folders:
                subprocess.Popen(
                    [sys.executable, str(SCRIPT_DIR / "library.py"),
                     "--scan", folder, "--serve"],
                    creationflags=subprocess.CREATE_NEW_CONSOLE
                )
            self.after(500, lambda: self.index_btn.configure(state="normal"))
            self._log("Library running at http://localhost:8401")
        threading.Thread(target=worker, daemon=True).start()

    def _set_status(self, iid: str, state: str):
        label = {"running": "Running...", "done": "Done", "error": "Error", "pending": "—"}
        try:
            vals = list(self.tree.item(iid, "values"))
            vals[2] = label.get(state, state)
            self.tree.item(iid, values=vals, tags=(state,))
        except Exception:
            pass


if __name__ == "__main__":
    app = Launcher()
    app.mainloop()
