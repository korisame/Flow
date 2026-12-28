#!/bin/bash
# One-line installer for Flow on Apple Silicon Macs:
#   curl -fsSL https://raw.githubusercontent.com/korisame/Flow/main/install.sh | bash
set -euo pipefail

REPO="${FLOW_REPO:-korisame/Flow}"
APP_DEST="/Applications/FlowSwift.app"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "Error: Flow requires macOS." >&2
  exit 1
fi

if [ "$(uname -m)" != "arm64" ]; then
  echo "Error: Prebuilt releases require Apple Silicon (M1 or newer)." >&2
  echo "You can still build from source with: swift build -c release" >&2
  exit 1
fi

RELEASE_API="https://api.github.com/repos/${REPO}/releases/latest"
echo "==> Fetching latest Flow release metadata from github.com/${REPO}..."
RELEASE_JSON=$(curl -fsSL "$RELEASE_API")

DMG_URL=$(printf '%s\n' "$RELEASE_JSON" | grep -oE "https://github\.com/${REPO}/releases/download/[^\"]*-arm64\.dmg" | head -n 1 || true)
SUMS_URL=$(printf '%s\n' "$RELEASE_JSON" | grep -oE "https://github\.com/${REPO}/releases/download/[^\"]*SHA256SUMS\.txt" | head -n 1 || true)

if [ -z "$DMG_URL" ]; then
  echo "Error: Could not find an Apple Silicon .dmg in the latest release." >&2
  exit 1
fi

DMG_NAME=$(basename "$DMG_URL")
TMP_DIR=$(mktemp -d)
MNT_DIR="$TMP_DIR/mnt"
mkdir -p "$MNT_DIR"

cleanup() {
  hdiutil detach "$MNT_DIR" -quiet 2>/dev/null || true
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

if [ -z "$SUMS_URL" ]; then
  echo "Error: SHA256SUMS.txt missing from release; refusing unverified download." >&2
  exit 1
fi

echo "==> Downloading $DMG_NAME..."
curl -fL --progress-bar "$DMG_URL" -o "$TMP_DIR/$DMG_NAME"

echo "==> Verifying SHA-256 checksum..."
curl -fsSL "$SUMS_URL" -o "$TMP_DIR/SHA256SUMS.txt"
(cd "$TMP_DIR" && shasum -a 256 -c SHA256SUMS.txt)

echo "==> Mounting image..."
hdiutil attach "$TMP_DIR/$DMG_NAME" -nobrowse -readonly -mountpoint "$MNT_DIR" >/dev/null

if [ ! -d "$MNT_DIR/FlowSwift.app" ]; then
  echo "Error: FlowSwift.app missing inside DMG." >&2
  exit 1
fi

# Stop any active Flow instance gracefully before replacing the bundle.
if pgrep -f '/Applications/FlowSwift.app/Contents/MacOS/FlowApp' >/dev/null 2>&1; then
  echo "==> Stopping running Flow instance..."
  pkill -TERM -f '/Applications/FlowSwift.app/Contents/MacOS/FlowApp' || true
  for _ in $(seq 1 20); do
    pgrep -f '/Applications/FlowSwift.app/Contents/MacOS/FlowApp' >/dev/null 2>&1 || break
    sleep 0.2
  done
fi

echo "==> Installing to $APP_DEST..."
APP_STAGING="${APP_DEST}.new"
rm -rf "$APP_STAGING" "${APP_DEST}.bak"
ditto "$MNT_DIR/FlowSwift.app" "$APP_STAGING"
xattr -dr com.apple.quarantine "$APP_STAGING" 2>/dev/null || true

if [ -d "$APP_DEST" ]; then
  mv "$APP_DEST" "${APP_DEST}.bak"
fi
mv "$APP_STAGING" "$APP_DEST"
rm -rf "${APP_DEST}.bak"

codesign --verify --strict --deep "$APP_DEST"

hdiutil detach "$MNT_DIR" -quiet || true

echo "==> Launching Flow..."
if [ -f "$HOME/Library/LaunchAgents/com.shaun.flowswift.plist" ]; then
  launchctl kickstart -k "gui/$(id -u)/com.shaun.flowswift"
else
  open -a "$APP_DEST"
fi
echo "Done! Look for the waveform icon in your macOS menu bar."
