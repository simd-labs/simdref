#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT="${SIMDREF_INSTALL_ROOT:-$HOME/.local/share/simdref}"
BIN_DIR="${SIMDREF_BIN_DIR:-$HOME/.local/bin}"
VENV_DIR="$INSTALL_ROOT/venv"

mkdir -p "$INSTALL_ROOT" "$BIN_DIR"

if command -v uv >/dev/null 2>&1; then
	export UV_CACHE_DIR="${UV_CACHE_DIR:-$INSTALL_ROOT/uv-cache}"
	mkdir -p "$UV_CACHE_DIR"
	uv venv "$VENV_DIR"
	# Build isolation stays on: a fresh `uv venv` carries no setuptools.
	uv pip install --python "$VENV_DIR/bin/python" "$REPO_DIR"
else
	python3 -m venv "$VENV_DIR"
	"$VENV_DIR/bin/pip" install --upgrade pip
	"$VENV_DIR/bin/pip" install "$REPO_DIR"
fi

"$VENV_DIR/bin/python" -m simdref update

ln -sf "$VENV_DIR/bin/simdref" "$BIN_DIR/simdref"
ln -sf "$VENV_DIR/bin/isa" "$BIN_DIR/isa"
ln -sf "$VENV_DIR/bin/simdref-lsp" "$BIN_DIR/simdref-lsp"

cat <<EOF
Installed simdref.

Commands:
  $BIN_DIR/isa doctor
  $BIN_DIR/isa _mm256_add_epi32
  $BIN_DIR/isa man _mm256_add_epi32

Manpages render on demand from the catalog DB. To pre-generate man7 pages
for \`man -M\` integration (~130k files): isa install-manpages
EOF
