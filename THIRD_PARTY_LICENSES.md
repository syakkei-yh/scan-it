# Third-Party Licenses & Attributions

Scan It! incorporates or downloads the following open-source software and models at build time or runtime.
We gratefully acknowledge their authors and contributors.

## NDLOCR-Lite ver.2
- **Author**: National Diet Library of Japan (国立国会図書館 NDLラボ)
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Source**: https://github.com/ndl-lab/ndlocr-lite
- **Notice**: OCR models (~177 MB) are downloaded automatically on first OCR run and cached locally on the user's machine. Model weights are not bundled inside the repository.

## UVDoc (`UVDoc_grid.onnx`)
- **Source**: `fredcallagan/uvdoc-grid-onnx` (Hugging Face Hub), derived from UVDoc document unwarping research.
- **Notice**: Model weights are downloaded automatically on first page dewarping run and cached locally on the user's machine.

## Core Open-Source Libraries
- **ONNX Runtime** — MIT License (Microsoft)
- **OpenCV (`opencv-python-headless`)** — Apache License 2.0
- **pikepdf** — Mozilla Public License 2.0 (MPL-2.0)
- **Pillow / pillow-heif** — HPND / BSD-3-Clause
- **pywebview** — BSD-3-Clause (Windows desktop UI shell)
- **PyObjC (Cocoa / Quartz / Vision)** — MIT License (macOS only)
- **Hugging Face Hub (`huggingface_hub`)** — Apache License 2.0
- **PyYAML / lxml / networkx / ordered-set / tqdm / psutil / requests / reportlab / pypdf / pypdfium2** — respective open-source licenses.
