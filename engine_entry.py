"""PyInstaller entrypoint for the standalone Scan It! Python IPC engine."""
from __future__ import annotations

import json
import multiprocessing
import sys


def main() -> None:
    multiprocessing.freeze_support()

    if "--smoke-test" in sys.argv:
        from engine.hybrid_ocr import is_ndlocr_available
        from engine.ipc_server import BookEngineHandler
        from engine.vision_ocr import is_vision_available

        handler = BookEngineHandler()
        health = handler.dispatch("health", {}, lambda _ev: None)
        payload = {
            "smoke_test": "ok",
            "platform": sys.platform,
            "ndlocr_available": is_ndlocr_available(),
            "vision_available": is_vision_available(),
            "health": health,
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return

    from engine.ipc_server import main as ipc_main

    ipc_main()


if __name__ == "__main__":
    main()
