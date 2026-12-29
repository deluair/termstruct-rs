#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -type f 2>/dev/null)" ]]; then
    echo "ERROR: .github/workflows files are forbidden (local CI only)." >&2
    find .github/workflows -type f >&2
    exit 1
fi

echo "[2/4] Running cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "[3/4] Running cargo clippy --workspace --all-targets -- -D warnings..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running cargo test --workspace --release..."
cargo test --workspace --release

echo "ALL CHECKS PASSED."
