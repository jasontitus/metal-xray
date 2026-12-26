#!/usr/bin/env bash
# One-line installer for metal-xray + cpu-xray CLIs, coding-agent skills, & optional local model stacks:
#   Tools + skills only:  curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash
#   + 32 GB+ Inkling GPU: curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-inkling
#   + 64 GB+ Mistral:     curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-mistral
#   + 128 GB+ DeepSeek:   curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-deepseek
set -euo pipefail

STACK=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --with-mistral|--stack=mistral) STACK="mistral"; shift ;;
    --with-deepseek|--stack=deepseek) STACK="deepseek"; shift ;;
    --with-inkling|--stack=inkling) STACK="inkling"; shift ;;
    --stack) STACK="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: install.sh [--with-mistral | --with-deepseek | --with-inkling] [--dry-run]"
      echo "  --dry-run        Print what would be done and change nothing"
      echo "  (no flags)       Install CLI + Claude/Antigravity/Codex agent skills"
      echo "  --with-mistral   Also install Sushi + Mistral 5 Nano (64 GB+ Mac) + X-Ray Step-210 adapter"
      echo "  --with-deepseek  Also install Sushi + DeepSeek-V4.1-Flash-1214 (128 GB+ Mac) + X-Ray-T1 adapter"
      echo "  --with-inkling   Also download Inkling-2-Mini Metal-Loop R6 MLX-8bit (32 GB+ Mac Metal specialist, 26.4B-A3.4B ~18.6 GB)"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

run_or_echo() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

is_apple_silicon_mac() {
  [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]
}

hf_download_repo() {
  local repo_id="$1"
  local local_dir="$2"
  local hf_venv="$HOME/.local/share/xray-hf-venv"

  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] hf download $repo_id --local-dir $local_dir"
    return 0
  fi

  if command -v hf >/dev/null 2>&1; then
    hf download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  if [ -x "$hf_venv/bin/hf" ]; then
    "$hf_venv/bin/hf" download "$repo_id" --local-dir "$local_dir"
    return 0
  fi

  # Tier 2: PEP-668-safe isolated venv when python3 -m venv + pip are available
  if python3 -m venv "$hf_venv" >/dev/null 2>&1 && "$hf_venv/bin/python3" -m pip install --quiet -U "huggingface_hub[cli]" >/dev/null 2>&1; then
    "$hf_venv/bin/hf" download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  rm -rf "$hf_venv" 2>/dev/null || true

  # Tier 3: Zero-dependency Python stdlib Hugging Face Hub downloader (works even when pip & python3-venv are missing!)
  echo "Downloading $repo_id -> $local_dir via built-in stdlib fetcher..."
  python3 - "$repo_id" "$local_dir" <<'PY'
import json, os, shutil, sys, urllib.parse, urllib.request
from pathlib import Path

repo_id, out_root = sys.argv[1], Path(sys.argv[2]).expanduser()
out_root.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or ""
if not token:
    tp = Path.home() / ".cache" / "huggingface" / "token"
    if tp.is_file():
        token = tp.read_text(encoding="utf-8").strip()

HUB = "https://huggingface.co"


def authorize(req):
    """Send the token to the Hub only: never to the storage host it redirects large files to."""
    if token and urllib.parse.urlsplit(req.full_url)[:2] == urllib.parse.urlsplit(HUB)[:2]:
        # Unlike a normal header, this one is not copied to the target of a redirect.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


class HubRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        req = super().redirect_request(*args)
        return req and authorize(req)


opener = urllib.request.build_opener(HubRedirects)
headers = {"User-Agent": "xray-stdlib-installer/1.0"}

req = authorize(urllib.request.Request(f"{HUB}/api/models/{repo_id}", headers=headers))
with opener.open(req, timeout=60) as resp:
    info = json.loads(resp.read().decode("utf-8"))

siblings = [s["rfilename"] for s in info.get("siblings", []) if s.get("rfilename") and not s["rfilename"].startswith(".gitattributes")]
for idx, rel in enumerate(siblings, 1):
    dst = out_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    quoted = "/".join(urllib.parse.quote(p, safe="") for p in rel.split("/"))
    f_req = authorize(urllib.request.Request(f"{HUB}/{repo_id}/resolve/main/{quoted}", headers=headers))
    tmp_dst = dst.with_name(dst.name + ".part")
    print(f"  [{idx}/{len(siblings)}] {rel}", flush=True)
    with opener.open(f_req, timeout=300) as r, tmp_dst.open("wb") as wf:
        shutil.copyfileobj(r, wf, length=4 << 20)
    tmp_dst.replace(dst)
print(f"Downloaded {len(siblings)} files to {out_root}")
PY
}

ensure_sushi() {
  if ! command -v sushi >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "Installing Sushi inference server via Homebrew..."
      run_or_echo brew install beamivalice/tap/sushi
    else
      echo "Install Homebrew (https://brew.sh) on macOS, then run: brew install beamivalice/tap/sushi" >&2
      [ "$DRY_RUN" = "1" ] || exit 1
    fi
  fi
}

setup_stack() {
  case "$STACK" in
    "")
      return 0
      ;;
    mistral)
      ADAPTER_DIR="$HOME/.sushi/adapters/Mistral-5-Nano-XRay"
      OUT_PACK="$HOME/.sushi/models/Mistral-5-Nano-95B-A7B-XRay"
      if ! is_apple_silicon_mac; then
        echo "Note: Sushi (Apple MLX) runs on Apple Silicon macOS (M1-M5); downloading PEFT/MLX adapter weights only on $(uname -s) $(uname -m)..."
        hf_download_repo sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi "$ADAPTER_DIR"
        echo ""
        echo "=== Downloaded Mistral 5 Nano X-Ray Step-210 Adapter -> $ADAPTER_DIR ==="
        echo "Serve the PEFT adapter ($ADAPTER_DIR/peft) on your Linux GPU server (e.g. vLLM) and run:"
        echo "  cpu-xray optimize <spec.json> --api-base http://127.0.0.1:8000/v1 --model <served-name> --k 8"
        return 0
      fi
      ensure_sushi
      if [ ! -f "$HOME/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/params.json" ]; then
        run_or_echo sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi
      fi
      hf_download_repo sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi "$ADAPTER_DIR"
      run_or_echo python3 "$ADAPTER_DIR/fold_into_sushi.py" --out-pack "$OUT_PACK"
      echo ""
      echo "=== Ready: Mistral 5 Nano + X-Ray Step-210 (64 GB+ Mac, 41-55 tok/s on M2 Max) ==="
      echo "1) Start Sushi:   sushi serve --model $OUT_PACK"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    deepseek)
      ADAPTER_DIR="$HOME/.sushi/adapters/DeepSeek-1214-XRay-T1"
      BASE_PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
      if ! is_apple_silicon_mac; then
        echo "Note: Sushi (Apple MLX) runs on Apple Silicon macOS (M1-M5); downloading DeepSeek-1214 X-Ray-T1 adapter bundle for Linux vLLM (dsv41_loop)..."
        hf_download_repo sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi "$ADAPTER_DIR"
        echo ""
        echo "=== Downloaded DeepSeek-V4.1-Flash-1214 X-Ray-T1 Adapter -> $ADAPTER_DIR ==="
        echo "Serve on Linux multi-GPU with vLLM + dsv41_loop (DSV41_LOOP_DIR=$ADAPTER_DIR/stage3_elite DSV41_LOOP_CONTROL_T1=1) and run:"
        echo "  cpu-xray optimize <spec.json> --api-base http://127.0.0.1:8000/v1 --model deepseek-1214-xray --k 8"
        return 0
      fi
      ensure_sushi
      if [ ! -d "$BASE_PACK" ]; then
        run_or_echo sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
      fi
      hf_download_repo sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi "$ADAPTER_DIR"
      echo ""
      echo "=== Ready: DeepSeek-V4.1-Flash-1214 + X-Ray-T1 (128 GB+ Mac Studio) ==="
      echo "1) Start Sushi:   sushi serve --model $BASE_PACK --loop $ADAPTER_DIR --loop-depth 1"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    inkling)
      MODEL_DIR="$HOME/.mlx-serve/models/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit"
      if ! is_apple_silicon_mac && [ "$DRY_RUN" != "1" ]; then
        echo "Note: Inkling-2-Mini-Metal-Loop-R6-MLX-8bit (~18.6 GB MLX 8-bit) requires Apple Silicon macOS (32 GB+ Mac) + mlx-serve."
        echo "Skipping 18.6 GB MLX checkpoint download on $(uname -s) $(uname -m). (Pass --with-mistral or --with-deepseek for Linux PEFT/vLLM adapters.)"
        return 0
      fi
      hf_download_repo sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit "$MODEL_DIR"
      echo ""
      echo "=== Ready: Inkling-2-Mini Metal-Loop R6 (32 GB+ Mac Metal Specialist, 26.4B-A3.4B ~18.6 GB) ==="
      echo "Serve with mlx-serve (https://github.com/ddalcu/mlx-serve):"
      echo "  mlx-serve --model $MODEL_DIR --port 11434"
      ;;
    *)
      echo "Unsupported --stack '$STACK' (choose: mistral, deepseek, inkling)" >&2
      exit 2
      ;;
  esac
}

REPO_URL="${XRAY_SOURCE_REPO:-https://github.com/jasontitus/metal-xray.git}"
TARBALL_URL="https://codeload.github.com/jasontitus/metal-xray/tar.gz/refs/heads/main"
INSTALL_DIR="${METAL_XRAY_HOME:-$HOME/.local/share/metal-xray}"
case "$INSTALL_DIR" in
  /*) ;;
  *) INSTALL_DIR="$PWD/$INSTALL_DIR" ;;  # the links made below need the full path
esac
BIN_DIR="${XRAY_BIN_DIR:-$HOME/.local/bin}"

refuse() {
  echo "install.sh: $1" >&2
  exit 1
}

is_install() {
  [ -f "$1/skills/metal-xray/scripts/metal-xray" ]
}

# Decide what to do with INSTALL_DIR before anything is changed. It may be any directory the user
# named: only one that holds metal-xray is ever updated or replaced, and none is deleted.
if [ -d "$INSTALL_DIR" ]; then
  INSTALL_DIR="$(CDPATH='' cd "$INSTALL_DIR" && pwd -P)"  # a symlink to the install stays in place
fi
if [ ! -e "$INSTALL_DIR" ] && [ ! -L "$INSTALL_DIR" ]; then
  ACTION="create"
elif [ ! -d "$INSTALL_DIR" ]; then
  refuse "$INSTALL_DIR exists and is not a directory. Nothing was changed."
elif [ -z "$(ls -A "$INSTALL_DIR")" ]; then
  ACTION="fill"
elif ! is_install "$INSTALL_DIR"; then
  refuse "$INSTALL_DIR is not empty and does not hold metal-xray. Nothing was changed. Move it away, or set METAL_XRAY_HOME to a new directory such as $INSTALL_DIR/metal-xray."
elif [ ! -e "$INSTALL_DIR/.git" ]; then  # .git is a file in a worktree or submodule
  ACTION="replace"
elif command -v git >/dev/null 2>&1; then
  ACTION="update"
else
  refuse "$INSTALL_DIR is a git checkout, but git is not available to update it. Nothing was changed."
fi

STAGING=""
PREVIOUS=""
cleanup() {
  # Stopped between the two moves: put the working install back.
  if [ -n "$PREVIOUS" ] && [ -d "$PREVIOUS" ] && [ ! -e "$INSTALL_DIR" ]; then
    mv "$PREVIOUS" "$INSTALL_DIR" || echo "install.sh: the previous install is in $PREVIOUS" >&2
  fi
  if [ -n "$STAGING" ]; then
    rm -rf "$STAGING" || true
  fi
}

# Download next to INSTALL_DIR and move the result into place only when it is complete.
fetch_install() {
  STAGING="$(mktemp -d "$(dirname "$INSTALL_DIR")/.metal-xray-install.XXXXXX")"
  trap cleanup EXIT
  if command -v git >/dev/null 2>&1; then
    git clone --depth 1 --quiet "$REPO_URL" "$STAGING/new"
  else
    mkdir "$STAGING/new"
    curl -fsSL "$TARBALL_URL" | tar -xz -C "$STAGING/new" --strip-components=1
  fi
  if ! is_install "$STAGING/new" || [ ! -f "$STAGING/new/skills/cpu-xray/scripts/cpu-xray" ]; then
    refuse "the download is not a complete metal-xray tree; $INSTALL_DIR was not changed."
  fi
  case "$ACTION" in
    fill) rmdir "$INSTALL_DIR" ;;
    replace)
      PREVIOUS="$INSTALL_DIR.previous-$(date +%Y%m%d)-$$"
      mv "$INSTALL_DIR" "$PREVIOUS"
      ;;
  esac
  if [ -e "$INSTALL_DIR" ] || [ -L "$INSTALL_DIR" ]; then  # mv would put the new tree inside it
    refuse "$INSTALL_DIR appeared during the download and was left alone. Run install.sh again."
  fi
  mv "$STAGING/new" "$INSTALL_DIR"
  if [ -n "$PREVIOUS" ]; then
    echo "Kept the previous install, with any changes made there, in $PREVIOUS (delete it when no longer needed)"
  fi
}

if [ "$DRY_RUN" = "1" ]; then
  if [ "$ACTION" = "update" ]; then
    echo "[dry-run] git -C $INSTALL_DIR pull --ff-only --quiet"
  elif command -v git >/dev/null 2>&1; then
    echo "[dry-run] git clone --depth 1 --quiet $REPO_URL $INSTALL_DIR"
  else
    echo "[dry-run] curl -fsSL $TARBALL_URL | tar -xz -C $INSTALL_DIR --strip-components=1"
  fi
  if [ "$ACTION" = "replace" ]; then
    echo "[dry-run] the present contents of $INSTALL_DIR would be moved aside, not deleted"
  fi
  echo "[dry-run] link metal-xray and cpu-xray into $BIN_DIR and into ~/.agents/skills, ~/.claude/skills, ~/.codex/skills"
  setup_stack
  exit 0
fi

mkdir -p "$(dirname "$INSTALL_DIR")"

if [ "$ACTION" = "update" ]; then
  git -C "$INSTALL_DIR" pull --ff-only --quiet
else
  fetch_install
fi
mkdir -p "$BIN_DIR"  # only now: it can be inside INSTALL_DIR

ln -sfn "$INSTALL_DIR/skills/metal-xray/scripts/metal-xray" "$BIN_DIR/metal-xray"
ln -sfn "$INSTALL_DIR/skills/cpu-xray/scripts/cpu-xray"     "$BIN_DIR/cpu-xray"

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
setup_stack
