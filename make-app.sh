#!/bin/bash
# Build a fresh staging bundle only. Never replaces the installed application.
set -euo pipefail
PROJ="$(cd "$(dirname "$0")" && pwd)"
BIN_DIR="$(cd "$PROJ" && swift build -c release --show-bin-path)"
BIN="$BIN_DIR/FlowApp"
CLI_BIN="$BIN_DIR/FlowCLI"
[ -f "$BIN" ] || { echo "Build release first"; exit 1; }
[ -f "$CLI_BIN" ] || { echo "Build release first (missing FlowCLI)"; exit 1; }
STAGE="$(mktemp -d "$PROJ/.build/stage-XXXXXX")"
APP="$STAGE/FlowSwift.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$PROJ/Resources/Info.plist" "$APP/Contents/Info.plist"
cp "$BIN" "$APP/Contents/MacOS/FlowApp"
cp "$CLI_BIN" "$APP/Contents/MacOS/FlowCLI"
chmod +x "$APP/Contents/MacOS/FlowCLI"
cp "$PROJ/Resources/AppIcon.icns" "$APP/Contents/Resources/"
for LPROJ in "$PROJ/Resources"/*.lproj; do
    [ ! -d "$LPROJ" ] || cp -R "$LPROJ" "$APP/Contents/Resources/"
done
for RESOURCE in "$BIN_DIR"/*.bundle; do
    [ ! -d "$RESOURCE" ] || cp -R "$RESOURCE" "$APP/Contents/Resources/"
done
# Reuse the installed app's signer so upgrades retain macOS permission matching.
# Set CODESIGN_IDENTITY explicitly for a different machine or ad-hoc development.
SIGNING_IDENTITY="${CODESIGN_IDENTITY:-}"
if [ -z "$SIGNING_IDENTITY" ] && [ -d /Applications/FlowSwift.app ]; then
    SIGNING_IDENTITY="$(codesign -dvv /Applications/FlowSwift.app 2>&1 | sed -n 's/^Authority=//p' | head -n 1)"
fi
codesign --force --sign "${SIGNING_IDENTITY:--}" "$APP/Contents/MacOS/FlowCLI"
codesign --force --sign "${SIGNING_IDENTITY:--}" "$APP"
codesign --verify --strict --deep "$APP"
echo "$APP"
