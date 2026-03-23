"""
VoiceScribe — Real-time audio transcription desktop app
Uses OpenAI Whisper for multilingual transcription
Supports microphone and system audio (loopback) devices
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import queue
import time
import os
import json
import datetime
import numpy as np

# ── Lazy imports (checked at runtime) ──────────────────────────────────────────
try:
    import sounddevice as sd
    SD_OK = True
except ImportError:
    SD_OK = False

try:
    import faster_whisper
    WHISPER_OK = True
except ImportError:
    WHISPER_OK = False

# ── Language list (Whisper-supported) ──────────────────────────────────────────
LANGUAGES = {
    "Auto-detect": None,
    "English": "en", "Spanish": "es", "French": "fr", "German": "de",
    "Italian": "it", "Portuguese": "pt", "Dutch": "nl", "Polish": "pl",
    "Russian": "ru", "Japanese": "ja", "Chinese": "zh", "Korean": "ko",
    "Arabic": "ar", "Turkish": "tr", "Hindi": "hi", "Bengali": "bn",
    "Urdu": "ur", "Vietnamese": "vi", "Thai": "th", "Indonesian": "id",
    "Malay": "ms", "Filipino": "tl", "Swahili": "sw", "Ukrainian": "uk",
    "Czech": "cs", "Slovak": "sk", "Hungarian": "hu", "Romanian": "ro",
    "Greek": "el", "Swedish": "sv", "Norwegian": "no", "Danish": "da",
    "Finnish": "fi", "Hebrew": "he", "Persian": "fa", "Catalan": "ca",
    "Croatian": "hr", "Serbian": "sr", "Bulgarian": "bg", "Lithuanian": "lt",
    "Latvian": "lv", "Estonian": "et", "Slovenian": "sl", "Azerbaijani": "az",
    "Georgian": "ka", "Armenian": "hy", "Kazakh": "kk", "Uzbek": "uz",
    "Macedonian": "mk", "Albanian": "sq", "Bosnian": "bs",
}

# faster-whisper model size → HuggingFace repo
MODEL_REPOS = {
    "tiny":     "Systran/faster-whisper-tiny",
    "base":     "Systran/faster-whisper-base",
    "small":    "Systran/faster-whisper-small",
    "medium":   "Systran/faster-whisper-medium",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
}

MODEL_SIZES = list(MODEL_REPOS.keys())

SAMPLE_RATE    = 16000
CHUNK_SECONDS  = 25    # seconds per transcription chunk
OVERLAP_SECONDS = 1   # overlap to avoid cutting words

# ── Color palette ──────────────────────────────────────────────────────────────
C = {
    "bg":       "#0D1117",
    "surface":  "#161B22",
    "border":   "#30363D",
    "accent":   "#58A6FF",
    "accent2":  "#3FB950",
    "danger":   "#F85149",
    "warn":     "#D29922",
    "text":     "#E6EDF3",
    "subtext":  "#8B949E",
    "input_bg": "#0D1117",
    "hover":    "#21262D",
}


# ══════════════════════════════════════════════════════════════════════════════
def is_model_cached(model_size: str) -> bool:
    """Return True if the model is already present in the HuggingFace cache."""
    try:
        from huggingface_hub import scan_cache_dir
        repo_id = MODEL_REPOS.get(model_size, f"Systran/faster-whisper-{model_size}")
        for repo in scan_cache_dir().repos:
            if repo.repo_id == repo_id:
                return True
        return False
    except Exception:
        return False  # assume not cached if we can't tell


# ══════════════════════════════════════════════════════════════════════════════
class TqdmProgressPatcher:
    """
    Context manager that monkey-patches tqdm so HuggingFace download
    progress is forwarded to a callback instead of printed to the console.

    callback signature: (current_bytes: int, total_bytes: int, filename: str)
    """

    def __init__(self, progress_callback):
        self._cb = progress_callback
        self._orig_tqdm = None
        self._orig_auto  = None

    def __enter__(self):
        import tqdm as tqdm_mod
        import tqdm.auto as tqdm_auto_mod

        cb = self._cb
        Base = tqdm_mod.tqdm

        class PatchedTqdm(Base):
            def __init__(self_, *args, **kwargs):
                kwargs["disable"] = True          # silence console output
                super().__init__(*args, **kwargs)
                self_._dl_filename = str(kwargs.get("desc", ""))

            def update(self_, n=1):
                super().update(n)
                try:
                    cb(int(self_.n), int(self_.total or 0), self_._dl_filename)
                except Exception:
                    pass

        self._orig_tqdm = tqdm_mod.tqdm
        self._orig_auto  = tqdm_auto_mod.tqdm
        tqdm_mod.tqdm      = PatchedTqdm
        tqdm_auto_mod.tqdm = PatchedTqdm
        return self

    def __exit__(self, *_):
        import tqdm as tqdm_mod
        import tqdm.auto as tqdm_auto_mod
        if self._orig_tqdm:
            tqdm_mod.tqdm      = self._orig_tqdm
        if self._orig_auto:
            tqdm_auto_mod.tqdm = self._orig_auto


# ══════════════════════════════════════════════════════════════════════════════
class AudioRecorder:
    """Records audio in a background thread and feeds chunks to a queue."""

    def __init__(self, device_index, chunk_sec, overlap_sec, sample_rate):
        self.device_index   = device_index
        self.chunk_samples  = int(chunk_sec * sample_rate)
        self.overlap_samples = int(overlap_sec * sample_rate)
        self.sample_rate    = sample_rate
        self._buffer        = np.zeros(0, dtype=np.float32)
        self._lock          = threading.Lock()
        self._stream        = None
        self.queue          = queue.Queue()
        self._running       = False

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0] if indata.ndim > 1 else indata.flatten()
        with self._lock:
            self._buffer = np.concatenate([self._buffer, mono.astype(np.float32)])
            while len(self._buffer) >= self.chunk_samples:
                chunk = self._buffer[:self.chunk_samples].copy()
                self.queue.put(chunk)
                self._buffer = self._buffer[self.chunk_samples - self.overlap_samples:]

    def start(self):
        self._running = True
        self._stream  = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device_index,
            callback=self._callback,
            blocksize=1024,
        )
        self._stream.start()

    def stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None


# ══════════════════════════════════════════════════════════════════════════════
class TranscriberWorker(threading.Thread):
    """Downloads (if needed), loads, and runs the Whisper model."""

    def __init__(self, model_size, language_code, audio_queue,
                 result_callback, status_callback, progress_callback):
        super().__init__(daemon=True)
        self.model_size        = model_size
        self.language_code     = language_code
        self.audio_queue       = audio_queue
        self.result_callback   = result_callback
        self.status_callback   = status_callback
        self.progress_callback = progress_callback  # (current, total, filename)
        self._stop_event       = threading.Event()

    # ── internal helpers ──────────────────────────────────────────────────────
    def _download(self):
        """Download model via HuggingFace hub with progress reporting."""
        from huggingface_hub import snapshot_download
        repo_id = MODEL_REPOS.get(self.model_size,
                                  f"Systran/faster-whisper-{self.model_size}")
        self.status_callback(f"⬇ Downloading {self.model_size} model…")
        self.progress_callback(0, 1, "starting…")
        with TqdmProgressPatcher(self.progress_callback):
            snapshot_download(repo_id=repo_id, local_files_only=False)

    def run(self):
        # ── 1. Download if not cached ─────────────────────────────────────────
        if not is_model_cached(self.model_size):
            try:
                self._download()
            except Exception as e:
                self.status_callback(f"❌ Download failed: {e}")
                self.progress_callback(-1, 1, "")   # -1 = hide bar
                return
        else:
            self.status_callback(f"⏳ Loading {self.model_size} model…")

        self.progress_callback(-1, 1, "")           # hide bar — download done

        # ── 2. Load model into memory ─────────────────────────────────────────
        self.status_callback(f"⏳ Loading {self.model_size} model into memory…")
        try:
            model = faster_whisper.WhisperModel(
                self.model_size,
                device="auto",
                compute_type="int8",
            )
        except Exception as e:
            self.status_callback(f"❌ Model load failed: {e}")
            return

        self.status_callback("🎙 Listening…")

        # ── 3. Transcription loop ─────────────────────────────────────────────
        while not self._stop_event.is_set():
            try:
                chunk = self.audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if np.abs(chunk).mean() < 0.002:
                continue

            try:
                t_start  = time.perf_counter()
                segments, info = model.transcribe(
                    chunk,
                    language=self.language_code,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 300},
                )
                text    = " ".join(s.text for s in segments).strip()
                elapsed = time.perf_counter() - t_start
                if text:
                    self.result_callback(text, elapsed)
                q_size     = self.audio_queue.qsize()
                queue_info = (f"  |  queue: {q_size} chunk{'s' if q_size != 1 else ''} pending"
                              if q_size else "")
                self.status_callback(
                    f"🎙 Listening…  |  last chunk: {elapsed:.2f}s{queue_info}")
            except Exception as e:
                self.status_callback(f"⚠ Transcription error: {e}")

        self.status_callback("⏹ Stopped.")

    def stop(self):
        self._stop_event.set()


# ══════════════════════════════════════════════════════════════════════════════
class VoiceScribeApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("VoiceScribe")
        self.geometry("820x700")
        self.minsize(680, 560)
        self.configure(bg=C["bg"])

        self._recorder: AudioRecorder | None = None
        self._worker: TranscriberWorker | None = None
        self._is_recording = False
        self._full_transcript: list[dict] = []

        self._setup_styles()
        self._build_ui()
        self._populate_devices()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if not SD_OK:
            self._show_dep_warning("sounddevice")
        if not WHISPER_OK:
            self._show_dep_warning("faster-whisper")

    # ── Styles ─────────────────────────────────────────────────────────────────
    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=C["bg"], foreground=C["text"],
                    fieldbackground=C["input_bg"], bordercolor=C["border"],
                    troughcolor=C["surface"], selectbackground=C["accent"],
                    selectforeground=C["bg"])
        s.configure("TCombobox", background=C["input_bg"],
                    foreground=C["text"], fieldbackground=C["input_bg"],
                    arrowcolor=C["subtext"])
        s.map("TCombobox", fieldbackground=[("readonly", C["input_bg"])],
              foreground=[("readonly", C["text"])])
        s.configure("TFrame",         background=C["bg"])
        s.configure("Surface.TFrame", background=C["surface"])
        s.configure("TLabel",              background=C["bg"],      foreground=C["text"])
        s.configure("Surface.TLabel",      background=C["surface"], foreground=C["text"])
        s.configure("SubSurface.TLabel",   background=C["surface"], foreground=C["subtext"])
        s.configure("Download.Horizontal.TProgressbar",
                    troughcolor=C["surface"], background=C["accent"],
                    bordercolor=C["border"],  lightcolor=C["accent"],
                    darkcolor=C["accent"])

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=C["surface"], pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎙 VoiceScribe", font=("Courier New", 20, "bold"),
                 bg=C["surface"], fg=C["accent"]).pack(side="left", padx=20)
        tk.Label(hdr, text="Real-time multilingual transcription",
                 font=("Courier New", 10), bg=C["surface"],
                 fg=C["subtext"]).pack(side="left", padx=4, pady=6)

        # Settings row
        sf = ttk.Frame(self, style="Surface.TFrame", padding=14)
        sf.pack(fill="x", padx=12, pady=(10, 0))

        def lbl(col, text):
            ttk.Label(sf, text=text, style="SubSurface.TLabel",
                      font=("Courier New", 9)).grid(row=0, column=col, sticky="w", padx=(0,4))

        lbl(0, "INPUT DEVICE")
        self._device_var = tk.StringVar()
        self._device_cb  = ttk.Combobox(sf, textvariable=self._device_var,
                                        state="readonly", font=("Courier New", 9))
        self._device_cb.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0,12))

        lbl(2, "LANGUAGE")
        self._lang_var = tk.StringVar(value="Auto-detect")
        ttk.Combobox(sf, textvariable=self._lang_var, values=list(LANGUAGES),
                     state="readonly", font=("Courier New", 9)
                     ).grid(row=1, column=2, columnspan=2, sticky="ew", padx=(0,12))

        lbl(4, "MODEL")
        self._model_var = tk.StringVar(value="base")
        ttk.Combobox(sf, textvariable=self._model_var, values=MODEL_SIZES,
                     state="readonly", font=("Courier New", 9), width=10
                     ).grid(row=1, column=4, columnspan=2, sticky="ew")

        sf.columnconfigure(1, weight=3)
        sf.columnconfigure(3, weight=2)
        sf.columnconfigure(5, weight=1)

        # ── Download progress panel (hidden until a download starts) ──────────
        self._dl_frame = tk.Frame(self, bg=C["surface"], pady=8)
        # packed dynamically in _update_download_bar

        dl_inner = tk.Frame(self._dl_frame, bg=C["surface"])
        dl_inner.pack(fill="x", padx=14)

        self._dl_label_var = tk.StringVar(value="Downloading model…")
        tk.Label(dl_inner, textvariable=self._dl_label_var,
                 font=("Courier New", 9, "bold"),
                 bg=C["surface"], fg=C["accent"]).pack(anchor="w")

        bar_row = tk.Frame(dl_inner, bg=C["surface"])
        bar_row.pack(fill="x", pady=(4, 0))

        self._dl_bar_var = tk.DoubleVar(value=0)
        self._dl_bar = ttk.Progressbar(
            bar_row,
            variable=self._dl_bar_var,
            maximum=100,
            mode="determinate",
            style="Download.Horizontal.TProgressbar",
        )
        self._dl_bar.pack(side="left", fill="x", expand=True)

        self._dl_pct_var = tk.StringVar(value="0%")
        tk.Label(bar_row, textvariable=self._dl_pct_var,
                 font=("Courier New", 9, "bold"),
                 bg=C["surface"], fg=C["accent"], width=6
                 ).pack(side="left", padx=(8, 0))

        self._dl_size_var = tk.StringVar(value="")
        tk.Label(dl_inner, textvariable=self._dl_size_var,
                 font=("Courier New", 8), bg=C["surface"],
                 fg=C["subtext"]).pack(anchor="w", pady=(2, 0))

        # Transcript area
        ta = tk.Frame(self, bg=C["border"])
        ta.pack(fill="both", expand=True, padx=12, pady=10)

        self._text = scrolledtext.ScrolledText(
            ta,
            font=("Courier New", 11),
            bg=C["input_bg"], fg=C["text"],
            insertbackground=C["accent"],
            selectbackground=C["accent"],
            selectforeground=C["bg"],
            relief="flat", bd=0,
            padx=14, pady=12,
            wrap="word",
            state="disabled",
        )
        self._text.pack(fill="both", expand=True, padx=1, pady=1)
        self._text.tag_config("timestamp", foreground=C["subtext"],
                              font=("Courier New", 9))
        self._text.tag_config("newtext", foreground=C["accent2"])

        # Status bar
        sb = tk.Frame(self, bg=C["surface"], height=28)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        self._status_var = tk.StringVar(value="Ready — press Record to start.")
        tk.Label(sb, textvariable=self._status_var,
                 font=("Courier New", 9), bg=C["surface"],
                 fg=C["subtext"], anchor="w").pack(side="left", padx=12, fill="x")
        self._char_var = tk.StringVar(value="0 chars")
        tk.Label(sb, textvariable=self._char_var,
                 font=("Courier New", 9), bg=C["surface"],
                 fg=C["subtext"]).pack(side="right", padx=12)

        # Button bar
        bb = tk.Frame(self, bg=C["bg"], pady=8)
        bb.pack(fill="x", padx=12)
        self._rec_btn = self._mk_btn(bb, "⏺  Record", C["accent2"], self._toggle_record)
        self._rec_btn.pack(side="left", padx=(0, 8))
        self._mk_btn(bb, "🗑  Clear",    C["danger"], self._clear_text).pack(side="left", padx=(0,8))
        self._mk_btn(bb, "💾  Save TXT", C["accent"], lambda: self._save("txt")).pack(side="left", padx=(0,8))
        self._mk_btn(bb, "📋  Save JSON",C["warn"],   lambda: self._save("json")).pack(side="left")

    def _mk_btn(self, parent, text, color, cmd):
        btn = tk.Button(
            parent, text=text, command=cmd,
            font=("Courier New", 10, "bold"),
            bg=C["surface"], fg=color,
            activebackground=C["hover"], activeforeground=color,
            relief="flat", bd=0, padx=14, pady=7, cursor="hand2",
            highlightthickness=1, highlightbackground=C["border"],
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=C["hover"]))
        btn.bind("<Leave>", lambda e: btn.config(bg=C["surface"]))
        return btn

    # ── Devices ────────────────────────────────────────────────────────────────
    def _populate_devices(self):
        if not SD_OK:
            self._device_cb["values"] = ["(sounddevice not installed)"]
            self._device_var.set("(sounddevice not installed)")
            return
        entries = []
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                label = f"[{i}] {d['name']}"
                label = ("🔊 " if any(k in d["name"].lower()
                         for k in ("loopback","monitor","stereo mix","what u hear","wave out"))
                         else "🎤 ") + label
                entries.append((i, label))
        self._device_map = {lbl: idx for idx, lbl in entries}
        self._device_cb["values"] = [lbl for _, lbl in entries]
        if entries:
            self._device_var.set(entries[0][1])

    # ── Record toggle ──────────────────────────────────────────────────────────
    def _toggle_record(self):
        if self._is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if not SD_OK or not WHISPER_OK:
            messagebox.showerror("Missing dependencies",
                                 "Install sounddevice and faster-whisper.\n"
                                 "See requirements.txt for details.")
            return
        label = self._device_var.get()
        device_idx = self._device_map.get(label)
        if device_idx is None:
            messagebox.showerror("Device error", "Select a valid input device.")
            return

        self._recorder = AudioRecorder(device_idx, CHUNK_SECONDS,
                                       OVERLAP_SECONDS, SAMPLE_RATE)
        self._recorder.start()

        self._worker = TranscriberWorker(
            self._model_var.get(),
            LANGUAGES.get(self._lang_var.get()),
            self._recorder.queue,
            self._on_text,
            self._on_status,
            self._on_progress,
        )
        self._worker.start()

        self._is_recording = True
        self._rec_btn.config(text="⏹  Stop", fg=C["danger"])
        self._set_status("⏳ Checking model cache…")

    def _stop_recording(self):
        if self._recorder:
            self._recorder.stop()
        if self._worker:
            self._worker.stop()
        self._is_recording = False
        self._rec_btn.config(text="⏺  Record", fg=C["accent2"])
        self._hide_download_bar()

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _on_text(self, text: str, elapsed: float):
        self.after(0, self._append_text, text, elapsed)

    def _on_status(self, msg: str):
        self.after(0, self._set_status, msg)

    def _on_progress(self, current: int, total: int, filename: str):
        self.after(0, self._update_download_bar, current, total, filename)

    # ── Download bar ───────────────────────────────────────────────────────────
    def _update_download_bar(self, current: int, total: int, filename: str):
        # -1 = signal to hide bar
        if current == -1:
            self._hide_download_bar()
            return

        # Show bar if not visible
        if not self._dl_frame.winfo_ismapped():
            self._dl_frame.pack(fill="x", padx=12, pady=(6, 0))
            self.update_idletasks()

        # Filename label — trim HF internal path prefixes
        short = filename.split("/")[-1].split("\\")[-1] if filename else ""
        if short:
            self._dl_label_var.set(f"⬇ Downloading: {short}")

        if total and total > 0:
            # Switch back to determinate mode if we were pulsing
            if self._dl_bar["mode"] == "indeterminate":
                self._dl_bar.stop()
                self._dl_bar.config(mode="determinate")

            pct = min(100.0, current / total * 100)
            self._dl_bar_var.set(pct)
            self._dl_pct_var.set(f"{pct:.0f}%")
            self._dl_size_var.set(f"{_fmt_bytes(current)} / {_fmt_bytes(total)}")
        else:
            # total unknown — pulse
            if self._dl_bar["mode"] != "indeterminate":
                self._dl_bar.config(mode="indeterminate")
                self._dl_bar.start(15)
            self._dl_pct_var.set("…")

    def _hide_download_bar(self):
        self._dl_bar.stop()
        self._dl_bar.config(mode="determinate")
        self._dl_bar_var.set(0)
        self._dl_pct_var.set("0%")
        self._dl_size_var.set("")
        self._dl_label_var.set("Downloading model…")
        if self._dl_frame.winfo_ismapped():
            self._dl_frame.pack_forget()

    # ── Transcript helpers ─────────────────────────────────────────────────────
    def _append_text(self, text: str, elapsed: float):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._full_transcript.append({"time": ts,
                                       "transcribe_sec": round(elapsed, 2),
                                       "text": text})

        speed_color = (C["accent2"] if elapsed < CHUNK_SECONDS * 0.8 else
                       C["warn"]    if elapsed < CHUNK_SECONDS          else
                       C["danger"])

        tag = f"speed_{id(text)}"
        self._text.config(state="normal")
        self._text.insert("end", f"\n[{ts}] ", "timestamp")
        self._text.insert("end", text, "newtext")
        self._text.insert("end", f"  ⏱{elapsed:.2f}s", tag)
        self._text.tag_config(tag, foreground=speed_color, font=("Courier New", 8))
        self._text.see("end")
        self._text.config(state="disabled")

        total = sum(len(e["text"]) for e in self._full_transcript)
        avg   = sum(e["transcribe_sec"] for e in self._full_transcript) / len(self._full_transcript)
        self._char_var.set(f"{total} chars  |  avg ⏱ {avg:.2f}s")
        self.after(2000, self._fade_last)

    def _fade_last(self):
        self._text.config(state="normal")
        try:
            self._text.tag_remove("newtext", self._text.index("newtext.first"), "end")
        except tk.TclError:
            pass
        self._text.config(state="disabled")

    def _set_status(self, msg: str):
        self._status_var.set(msg)

    # ── Clear / Save ───────────────────────────────────────────────────────────
    def _clear_text(self):
        if messagebox.askyesno("Clear transcript", "Delete all transcribed text?"):
            self._full_transcript.clear()
            self._text.config(state="normal")
            self._text.delete("1.0", "end")
            self._text.config(state="disabled")
            self._char_var.set("0 chars")

    def _save(self, fmt: str):
        if not self._full_transcript:
            messagebox.showinfo("Nothing to save", "Transcribe some audio first.")
            return
        ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default = f"transcript_{ts}.{fmt}"
        path    = filedialog.asksaveasfilename(
            defaultextension=f".{fmt}",
            filetypes=[("Text file","*.txt")] if fmt=="txt" else [("JSON file","*.json")],
            initialfile=default, title="Save transcript",
        )
        if not path:
            return
        try:
            if fmt == "txt":
                lines = [f"[{e['time']}] (⏱{e.get('transcribe_sec','?')}s) {e['text']}"
                         for e in self._full_transcript]
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
            else:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"created": ts,
                               "language": self._lang_var.get(),
                               "model": self._model_var.get(),
                               "entries": self._full_transcript},
                              f, ensure_ascii=False, indent=2)
            messagebox.showinfo("Saved", f"Transcript saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    # ── Misc ───────────────────────────────────────────────────────────────────
    def _show_dep_warning(self, pkg: str):
        self._text.config(state="normal")
        self._text.insert("end",
            f"\n⚠  Missing package: {pkg}\n"
            f"   Run: pip install {pkg}\n"
            f"   Or:  pip install -r requirements.txt\n",
            "timestamp",
        )
        self._text.config(state="disabled")

    def _on_close(self):
        self._stop_recording()
        self.destroy()


# ── Utility ────────────────────────────────────────────────────────────────────
def _fmt_bytes(b: int) -> str:
    if b >= 1_073_741_824: return f"{b/1_073_741_824:.1f} GB"
    if b >= 1_048_576:     return f"{b/1_048_576:.1f} MB"
    if b >= 1024:          return f"{b/1024:.1f} KB"
    return f"{b} B"


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = VoiceScribeApp()
    app.mainloop()
