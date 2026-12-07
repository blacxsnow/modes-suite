#!/usr/bin/env bash
# Install a user-local desktop entry + icon for Modes.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS="$DATA/applications"
ICONS="$DATA/icons/hicolor/scalable/apps"

if [[ ! -x "$HERE/target/release/modes" ]]; then
  ( cd "$HERE" && cargo build --release -p modes-native )
fi
chmod +x "$HERE/run-native.sh" 2>/dev/null || true

mkdir -p "$APPS" "$ICONS"
sed "s|@EXEC@|$HERE/run-native.sh|g" "$HERE/modes.desktop" > "$APPS/modes.desktop"
chmod +x "$APPS/modes.desktop"
cp "$HERE/assets/modes.svg" "$ICONS/modes.svg"

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$APPS/modes.desktop" || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$DATA/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Installed: $APPS/modes.desktop"
echo "Icon:      $ICONS/modes.svg"
echo "Launch with: gtk-launch modes    (or from the application menu)"
