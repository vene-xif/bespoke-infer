#!/usr/bin/env bash
# Build cherry-inkling2-vulkan + bespoke-shell and install into /mnt/dura/inkling/
set -euo pipefail
cd "$(dirname "$0")/../../../.."
cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
mkdir -p /mnt/dura/inkling/bin /mnt/dura/inkling/shell-logs
cp -f "${TARGET_DIR}/release/cherry-inkling2-vulkan" /mnt/dura/inkling/bin/cherry-inkling2-vulkan.new
cp -f "${TARGET_DIR}/release/bespoke-shell" /mnt/dura/inkling/bin/bespoke-shell.new
mv -f /mnt/dura/inkling/bin/cherry-inkling2-vulkan.new /mnt/dura/inkling/bin/cherry-inkling2-vulkan
mv -f /mnt/dura/inkling/bin/bespoke-shell.new /mnt/dura/inkling/bin/bespoke-shell
cp -f bespoke-infer/configs/shell-cherry-inkling2.toml /mnt/dura/inkling/shell-cherry-inkling2.toml
echo "Installed to /mnt/dura/inkling/bin/ (launch with: inkling2_bespoke start)"
