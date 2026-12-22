#!/usr/bin/env bash
# One-line installer for metal-xray + bundled cpu-xray CLIs & coding-agent skills:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash
set -euo pipefail

REPO_URL="${XRAY_SOURCE_REPO:-https://github.com/jasontitus/metal-xray.git}"
INSTALL_DIR="${METAL_XRAY_HOME:-$HOME/.local/share/metal-xray}"
BIN_DIR="${XRAY_BIN_DIR:-$HOME/.local/bin}"

mkdir -p "$(dirname "$INSTALL_DIR")" "$BIN_DIR"

if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only --quiet
else
  rm -rf "$INSTALL_DIR"
  git clone --depth 1 --quiet "$REPO_URL" "$INSTALL_DIR"
fi

# Zero-dependency launcher symlinks (PEP-668 safe on macOS Homebrew & Linux)
ln -sfn "$INSTALL_DIR/skills/metal-xray/scripts/metal-xray" "$BIN_DIR/metal-xray"
ln -sfn "$INSTALL_DIR/skills/cpu-xray/scripts/cpu-xray"     "$BIN_DIR/cpu-xray"

# Register coding-agent skills across .agents, Claude Code, and Codex
for skill_root in "$HOME/.agents/skills" "$HOME/.claude/skills" "$HOME/.codex/skills"; do
  mkdir -p "$skill_root"
  for sk in metal-xray cpu-xray; do
    if [ ! -e "$skill_root/$sk" ] || [ -L "$skill_root/$sk" ]; then
      ln -sfn "$INSTALL_DIR/skills/$sk" "$skill_root/$sk"
    fi
  done
done

echo "Installed metal-xray & cpu-xray CLIs -> $BIN_DIR/{metal-xray,cpu-xray}"
echo "Linked metal-xray & cpu-xray agent skills -> ~/.agents/skills, ~/.claude/skills, ~/.codex/skills"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Note: add $BIN_DIR to your PATH (export PATH=\"$BIN_DIR:\$PATH\")" ;;
esac
"$BIN_DIR/metal-xray" --help >/dev/null
"$BIN_DIR/cpu-xray" doctor || true
