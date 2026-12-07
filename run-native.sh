#!/usr/bin/env bash
# Launch the native Rust desktop app (winit + wgpu/Vulkan + egui).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/target/release/modes"

if [[ ! -x "$BIN" ]]; then
  ( cd "$HERE" && cargo build --release -p modes-native )
fi

# Do not force a driver or GPU here. The app enumerates every Vulkan adapter,
# prefers a discrete NVIDIA GPU, and falls back to AMD/Intel/virtual hardware.
# Use MODES_GPU=<name> to select a specific adapter, or NVIDIA PRIME variables
# such as __NV_PRIME_RENDER_OFFLOAD=1 if your system needs them.
exec "$BIN" "$@"
