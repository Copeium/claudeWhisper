# VoiceScribe.spec
# PyInstaller spec file — run with:  pyinstaller VoiceScribe.spec

import sys
from PyInstaller.utils.hooks import collect_all

block_cipher = None

# collect_all grabs submodules + data files + binaries for each package
datas, binaries, hiddenimports_collected = [], [], []
for pkg in ["faster_whisper", "ctranslate2", "sounddevice", "tokenizers", "numpy",
            "huggingface_hub", "tqdm"]:
    d, b, h = collect_all(pkg)
    datas     += d
    binaries  += b
    hiddenimports_collected += h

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
    [],
    exclude_binaries=True,
    name="VoiceScribe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,           # No terminal window pops up
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,            # Replace None with "icon.ico" if you have one
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VoiceScribe",
)
