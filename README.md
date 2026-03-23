# 🎙 VoiceScribe — Real-time Multilingual Transcription

A desktop Python app that transcribes from your **microphone** or **system
audio** in real-time, powered by OpenAI Whisper.

---

## ✅ Requirements

- Python 3.9 or newer
- `tkinter` (usually bundled with Python)

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python transcriber.py
```

---

## 🖥 Setup by Platform

### Windows
1. Right-click the speaker icon → **Sounds** → **Recording** tab.
2. Right-click an empty area → **Show Disabled Devices**.
3. Enable **Stereo Mix** (may be named "What U Hear").
4. In VoiceScribe, select **🔊 Stereo Mix** from the device list to capture
   system audio, or keep the default microphone for voice input.

### macOS
1. Install [BlackHole](https://github.com/ExistentialAudio/BlackHole) (free).
2. Set BlackHole as your system output in **System Preferences → Sound**.
3. Select **BlackHole** in VoiceScribe's device list.

### Linux (PulseAudio / PipeWire)
A **Monitor** source is created automatically.  
In VoiceScribe, select the device named e.g.:
> 🔊 Monitor of Built-in Audio Analog Stereo

---

## ⚙️ Settings

| Setting | Description |
|---------|-------------|
| **Input Device** | Microphone (🎤) or system loopback (🔊) |
| **Language** | Pick a specific language or let Whisper auto-detect |
| **Model** | Bigger = more accurate, slower. `base` is a good default. |

### Model size guide

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny  | 75 MB | ⚡⚡⚡⚡ | ★★☆☆ |
| base  | 145 MB | ⚡⚡⚡ | ★★★☆ |
| small | 466 MB | ⚡⚡ | ★★★☆ |
| medium | 1.5 GB | ⚡ | ★★★★ |
| large-v3 | 3 GB | 🐢 | ★★★★★ |

Models are downloaded automatically the first time they are used.

---

## 💾 Saving

- **Save TXT** — plain text with timestamps, one line per segment.
- **Save JSON** — structured JSON with metadata (language, model, timestamps).

---

## 🌍 Supported Languages

Auto-detect + 50+ languages including:
English, Spanish, French, German, Italian, Portuguese, Dutch, Polish,
Russian, Japanese, Chinese, Korean, Arabic, Turkish, Hindi, Bengali,
Vietnamese, Thai, Indonesian, and many more.

---

## 🔧 Troubleshooting

**"No module named 'sounddevice'"** → `pip install sounddevice`

**"No module named 'faster_whisper'"** → `pip install faster-whisper`

**No audio detected (silence skipped)** → Raise your microphone volume or
move closer. The app skips chunks where average amplitude < 0.002.

**Model download is slow** → Models are cached after first download in
`~/.cache/huggingface/hub/`. You only wait once per model size.

**Choppy transcription** → Switch to a smaller model (`tiny` or `base`) or
increase `CHUNK_SECONDS` at the top of `transcriber.py`.
