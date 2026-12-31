# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Windows Scan It! desktop application."""
from pathlib import Path
import importlib.util
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
ICON_PATH = ROOT / "desktop-app" / "assets" / "icon.ico"

datas = [
    (str(ROOT / "desktop-app" / "ui" / "index.html"), "ui"),
]
if ICON_PATH.is_file():
    datas.append((str(ICON_PATH), "assets"))

binaries = []
hiddenimports = [
    "engine",
    "engine.paths",
    "engine.ipc_server",
    "engine.project_store",
    "engine.image_io",
    "engine.book_profiler",
    "engine.book_boundary_engine",
    "engine.page_pipeline",
    "engine.finger_remover",
    "engine.uvdoc_dewarper",
    "engine.anomaly_detector",
    "engine.vision_ocr",
    "engine.ndlocr_engine",
    "engine.hybrid_ocr",
    "engine.markdown_exporter",
    "engine.cjk_pdf_exporter",
    "engine.aglaia_plugins",
    "engine.aglaia_plugins.physical_paper_detector",
    "engine.aglaia_plugins.scansnap_tone_renderer",
    "engine.aglaia_plugins.vertical_spine_dewarper",
    # ndlocr-lite top-level flat modules
    "character_inclusion",
    "deim",
    "model_download",
    "ndl_parser",
    "ocr",
    "parseq",
    "tablecenternet",
    "tcy_wrapper",
    "pillow_heif",
    "psutil",
    "webview",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
]

for pkg in ("reading_order", "optional_features"):
    hiddenimports += collect_submodules(pkg)

for pkg in ("onnxruntime", "pikepdf", "pillow_heif", "lxml", "webview", "pythonnet", "clr_loader"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

ocr_spec = importlib.util.find_spec("ocr")
if ocr_spec and ocr_spec.origin:
    site_root = Path(ocr_spec.origin).resolve().parent
    cfg_dir = site_root / "config"
    if cfg_dir.is_dir():
        datas.append((str(cfg_dir), "config"))

a = Analysis(
    [str(ROOT / "desktop-app" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib", "scipy", "PySide6", "PyQt6", "jax", "jaxlib",
        "transformers", "mlx",
        # Keep pillow_heif (Windows HEIC decode) & tkinter (filedialog fallback), drop unused heavy packages
        "pypdfium2", "pypdfium2_raw", "reportlab", "pypdf", "hf_xet",
        "onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools", "onnxruntime.datasets",
        "pytest", "unittest", "IPython",
    ],
    noarchive=False,
)

# Prune non-runtime onnxruntime subpackages collected as data/binaries by collect_all
_ORT_DROP_PARTS = ("onnxruntime/transformers/", "onnxruntime/quantization/", "onnxruntime/tools/", "onnxruntime/datasets/")
a.datas = [entry for entry in a.datas if not any(p in entry[0].replace("\\", "/") for p in _ORT_DROP_PARTS)]
a.binaries = [entry for entry in a.binaries if not any(p in entry[0].replace("\\", "/") for p in _ORT_DROP_PARTS)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScanIt",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ScanIt",
)
