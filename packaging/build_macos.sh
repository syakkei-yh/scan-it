#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
APP_NAME="Scan It!.app"
DIST_DIR="$PROJECT_ROOT/dist"
APP_BUNDLE="$DIST_DIR/$APP_NAME"
DMG_STAGING="$DIST_DIR/dmg-staging"
ARCH="$(uname -m)"
DMG_OUT="$DIST_DIR/ScanIt-macOS-${ARCH}.dmg"

echo "[1/5] Building standalone frozen Python engine (PyInstaller)..."
rm -rf "$PROJECT_ROOT/build/scan_it_engine" "$DIST_DIR/scan-it-engine"
"$PYTHON_BIN" -m PyInstaller --noconfirm "$PROJECT_ROOT/packaging/scan_it_engine.spec"

echo "[2/5] Smoke-testing frozen engine binary..."
"$DIST_DIR/scan-it-engine/scan-it-engine" --smoke-test

echo "[3/5] Building native SwiftUI release binary..."
cd "$PROJECT_ROOT/macos-app"
swift build -c release
BIN_PATH="$(swift build -c release --show-bin-path)/BookPDFStudio"
strip -x "$BIN_PATH" || true
cd "$PROJECT_ROOT"

echo "[4/5] Assembling standalone $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"
cp "$BIN_PATH" "$APP_BUNDLE/Contents/MacOS/BookPDFStudio"
chmod +x "$APP_BUNDLE/Contents/MacOS/BookPDFStudio"
cp "$PROJECT_ROOT/macos-app/Resources/Info.plist" "$APP_BUNDLE/Contents/Info.plist"
cp "$PROJECT_ROOT/macos-app/Resources/AppIcon.icns" "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
cp -R "$DIST_DIR/scan-it-engine" "$APP_BUNDLE/Contents/Resources/engine-bin"
chmod +x "$APP_BUNDLE/Contents/Resources/engine-bin/scan-it-engine"

# Ad-hoc sign nested binaries and bundle cleanly for Apple Silicon execution
codesign --force --deep --sign - "$APP_BUNDLE"

echo "[5/5] Creating drag-to-install DMG: $DMG_OUT..."
rm -rf "$DMG_STAGING" "$DMG_OUT"
mkdir -p "$DMG_STAGING"
cp -R "$APP_BUNDLE" "$DMG_STAGING/"
ln -s /Applications "$DMG_STAGING/Applications"
hdiutil create \
  -volname "Scan It!" \
  -srcfolder "$DMG_STAGING" \
  -ov \
  -format UDZO \
  "$DMG_OUT"
rm -rf "$DMG_STAGING"

ls -lh "$DMG_OUT"
echo "Done! Standalone macOS DMG created at: $DMG_OUT"
