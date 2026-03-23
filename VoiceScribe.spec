# VoiceScribe.spec
# PyInstaller spec file — run with:  pyinstaller VoiceScribe.spec --noconfirm --clean

import sys
from PyInstaller.utils.hooks import collect_all, copy_metadata

block_cipher = None

# collect_all grabs submodules + data files + binaries for each package
datas, binaries, hiddenimports_collected = [], [], []
for pkg in ["faster_whisper", "ctranslate2", "sounddevice", "tokenizers", "numpy",
            "huggingface_hub", "tqdm", "requests"]:
    d, b, h = collect_all(pkg)
    datas     += d
    binaries  += b
    hiddenimports_collected += h

# copy_metadata fixes runtime AttributeError (e.g. numpy getlock, importlib.metadata)
# Some packages inspect their own metadata at runtime — without this they crash
for pkg in ["numpy", "faster_whisper", "ctranslate2", "tokenizers",
            "huggingface_hub", "tqdm", "sounddevice", "filelock",
            "packaging", "requests", "certifi", "urllib3", "charset_normalizer"]:
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass  # skip if package not installed or has no metadata

a = Analysis(
    ["transcriber.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports_collected + [
        "sounddevice",
        "numpy",
        "faster_whisper",
        "ctranslate2",
        "tokenizers",
        "huggingface_hub",
        "tqdm",
        "av",
        "tkinter",
        "tkinter.ttk",
        "tkinter.scrolledtext",
        "tkinter.filedialog",
        "tkinter.messagebox",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "PIL", "cv2", "PyQt5", "wx"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,       # ← include binaries directly in the exe
    a.zipfiles,       # ← include zipfiles directly in the exe
    a.datas,          # ← include datas directly in the exe
    name="VoiceScribe v1.1",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="icon.ico",   
    # one-file mode: everything packed into a single .exe
    # comment out the COLLECT block below when using this mode
)

# ── One-folder mode (comment out exe binaries/datas above, uncomment this) ──
# coll = COLLECT(
#     exe,
#     a.binaries,
#     a.zipfiles,
#     a.datas,
#     strip=False,
#     upx=True,
#     upx_exclude=[],
#     name="VoiceScribe",
# )
