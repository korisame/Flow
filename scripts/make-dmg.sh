#!/bin/bash
# Build a distributable public Apple Silicon DMG with ad-hoc code signing.
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/.." && pwd)"
VERSION=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$PROJ/Resources/Info.plist")
DIST_DIR="$PROJ/.build/release-dist"
DMG_NAME="Flow-${VERSION}-arm64.dmg"
DMG_PATH="$DIST_DIR/$DMG_NAME"
DMG_ROOT="$DIST_DIR/dmg-root"

echo "==> Building release binary for Flow $VERSION..."
(cd "$PROJ" && swift build -c release -j 2)

echo "==> Staging public bundle (signing identity: ${CODESIGN_IDENTITY:--})..."
STAGED_APP=$(CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}" /bin/bash "$PROJ/make-app.sh" | tail -n 1)
trap 'rm -rf "$(dirname "$STAGED_APP")" "$DMG_ROOT"' EXIT

codesign --verify --strict --deep "$STAGED_APP"

rm -rf "$DMG_ROOT" "$DMG_PATH" "$DIST_DIR/SHA256SUMS.txt"
mkdir -p "$DMG_ROOT"
ditto "$STAGED_APP" "$DMG_ROOT/FlowSwift.app"
ln -s /Applications "$DMG_ROOT/Applications"

cat > "$DMG_ROOT/Read Me First.txt" <<EOF
Flow $VERSION for macOS (Apple Silicon)
======================================

1. Drag FlowSwift.app into the Applications folder.
2. Because this open-source release is ad-hoc signed without a paid Apple
   Developer ID certificate, macOS Gatekeeper may block browser downloads.

Fastest install (clears quarantine automatically):
  brew install --cask korisame/tap/flow
or:
  curl -fsSL https://raw.githubusercontent.com/korisame/Flow/main/install.sh | bash

If you dragged FlowSwift.app manually from this DMG and macOS warns you:
  xattr -dr com.apple.quarantine /Applications/FlowSwift.app
EOF

hdiutil create \
  -volname "Flow $VERSION" \
  -srcfolder "$DMG_ROOT" \
  -ov \
  -format UDZO \
  -imagekey zlib-level=9 \
  "$DMG_PATH" >/dev/null

(cd "$DIST_DIR" && shasum -a 256 "$DMG_NAME" > SHA256SUMS.txt)
ls -lh "$DMG_PATH" "$DIST_DIR/SHA256SUMS.txt"
cat "$DIST_DIR/SHA256SUMS.txt"
