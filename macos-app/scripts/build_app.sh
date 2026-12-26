#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$APP_SRC_DIR/.." && pwd)"
APP_NAME="Scan It!.app"
OUT_APP="$PROJECT_ROOT/$APP_NAME"
INSTALL_APP="/Applications/$APP_NAME"

echo "[1/3] Building SwiftUI release binary (SwiftPM)..."
cd "$APP_SRC_DIR"
swift build -c release

BIN_PATH="$(swift build -c release --show-bin-path)/BookPDFStudio"
if [[ ! -f "$BIN_PATH" ]]; then
  echo "ERROR: Binary not found at $BIN_PATH"
  exit 1
fi
strip -x "$BIN_PATH" || true

echo "[2/3] Packaging $OUT_APP..."
PRESERVED_ENGINE_BIN=""
if [[ -d "$PROJECT_ROOT/dist/scan-it-engine" ]]; then
  PRESERVED_ENGINE_BIN="$PROJECT_ROOT/dist/scan-it-engine"
elif [[ -d "$INSTALL_APP/Contents/Resources/engine-bin" ]]; then
  TMP_ENGINE_BIN="$(mktemp -d)/engine-bin"
  cp -R "$INSTALL_APP/Contents/Resources/engine-bin" "$TMP_ENGINE_BIN"
  PRESERVED_ENGINE_BIN="$TMP_ENGINE_BIN"
fi

rm -rf "$OUT_APP"
mkdir -p "$OUT_APP/Contents/MacOS" "$OUT_APP/Contents/Resources"
cp "$BIN_PATH" "$OUT_APP/Contents/MacOS/BookPDFStudio"
chmod +x "$OUT_APP/Contents/MacOS/BookPDFStudio"
cp "$APP_SRC_DIR/Resources/Info.plist" "$OUT_APP/Contents/Info.plist"
if [[ -f "$APP_SRC_DIR/Resources/AppIcon.icns" ]]; then
  cp "$APP_SRC_DIR/Resources/AppIcon.icns" "$OUT_APP/Contents/Resources/AppIcon.icns"
fi

if [[ -n "$PRESERVED_ENGINE_BIN" && -x "$PRESERVED_ENGINE_BIN/scan-it-engine" ]]; then
  cp -R "$PRESERVED_ENGINE_BIN" "$OUT_APP/Contents/Resources/engine-bin"
  chmod +x "$OUT_APP/Contents/Resources/engine-bin/scan-it-engine"
else
  rsync -a \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='.DS_Store' \
    --exclude='.pytest_cache' \
    --exclude='*.tmp' \
    --exclude='*.bak' \
    "$PROJECT_ROOT/engine/" "$OUT_APP/Contents/Resources/engine/"
fi

codesign --force --deep --sign - "$OUT_APP" >/dev/null 2>&1 || true

rm -rf "$INSTALL_APP"
cp -R "$OUT_APP" "$INSTALL_APP"

echo "[3/3] Done! App bundle installed at: $INSTALL_APP"
