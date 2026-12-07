#!/usr/bin/env bash
# Build a self-contained Linux release tarball.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
NAME="modes-${VERSION}-linux-x86_64"
OUT="$HERE/dist/$NAME"

echo "==> Building release binary"
cargo build --release -p modes-native

echo "==> Staging $NAME"
rm -rf "$OUT"
mkdir -p "$OUT"
install -Dm755 target/release/modes "$OUT/modes"
install -Dm644 LICENSE "$OUT/LICENSE"
install -Dm644 THIRD_PARTY_LICENSES.md "$OUT/THIRD_PARTY_LICENSES.md"
install -Dm644 README.md "$OUT/README.md"
install -Dm644 AUTHORS "$OUT/AUTHORS"
install -Dm644 CHANGELOG.md "$OUT/CHANGELOG.md"
cp -R licenses "$OUT/licenses"
install -Dm644 modes.desktop "$OUT/modes.desktop.in"
install -Dm644 assets/modes.svg "$OUT/modes.svg"
cp -R docs "$OUT/docs"

cat > "$OUT/install.sh" <<'INSTALL'
#!/usr/bin/env bash
# Install Modes for the current user (or PREFIX=/usr/local ./install.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"

install -Dm755 "$HERE/modes" "$PREFIX/bin/modes"
install -Dm644 "$HERE/modes.svg" "$DATA/icons/hicolor/scalable/apps/modes.svg"
mkdir -p "$DATA/applications"
sed "s|@EXEC@|$PREFIX/bin/modes|g" "$HERE/modes.desktop.in" > "$DATA/applications/modes.desktop"
chmod +x "$DATA/applications/modes.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DATA/applications" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$DATA/icons/hicolor" >/dev/null 2>&1 || true
echo "Installed $PREFIX/bin/modes"
echo "Desktop entry: $DATA/applications/modes.desktop"
INSTALL
chmod +x "$OUT/install.sh"

echo "==> Creating tarball"
tar -C "$HERE/dist" -czf "$HERE/dist/$NAME.tar.gz" "$NAME"
sha256sum "$HERE/dist/$NAME.tar.gz" > "$HERE/dist/$NAME.tar.gz.sha256"

echo "Release: $HERE/dist/$NAME.tar.gz"
