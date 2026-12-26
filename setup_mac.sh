#!/usr/bin/env bash
# install_env_macos.sh — TensorFlow 1.12 + SUMO on macOS.
#
# Usage:
#   bash install_env_macos.sh              # headless SUMO
#   bash install_env_macos.sh --gui        # also install XQuartz + sumo-gui
#   bash install_env_macos.sh --no-persist # do not edit!!
#   bash install_env_macos.sh --tap cts198859/sumo   # force 
#
# Idempotent: re-running reuses an existing conda env .

set -euo pipefail

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
PERSIST=1
WITH_GUI=0
USE_TAP=""
CONDA_ENV="${CONDA_ENV:-tf112}"
TF_VERSION="${TF_VERSION:-1.12.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gui)         WITH_GUI=1; shift ;;
    --no-persist)  PERSIST=0; shift ;;
    --tap)         USE_TAP="$2"; shift 2 ;;
    -h|--help)     sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

info() { printf '\033[1;34m[info]\033[0m  %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m  %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------
[[ "$(uname -s)" == "Darwin" ]] || die "This script is for macOS only."

have brew  || die "Homebrew not found. Install it from https://brew.sh"
have conda || die "conda not found. Install Miniconda: https://docs.conda.io/en/latest/miniconda.html"

ARCH="$(uname -m)"
BREW_PREFIX="$(brew --prefix)"
info "macOS $(sw_vers -productVersion), arch=$ARCH, brew prefix=$BREW_PREFIX"

# TF 1.12 has no arm64 macOS wheel. Force an x86_64 conda env so Rosetta is used.
if [[ "$ARCH" == "arm64" ]]; then
  CONDA_SUBDIR=osx-64
  export CONDA_SUBDIR
  warn "Apple Silicon detected: creating an x86_64 conda env (Rosetta required)."
  warn "If Rosetta is missing, run: softwareupdate --install-rosetta --agree-to-license"
fi

# ---------------------------------------------------------------------------
# 1. Conda env with Python 3.6 (the only Python TF 1.12 supports)
# ---------------------------------------------------------------------------
info "Creating conda env '$CONDA_ENV' (python=3.6)"
if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
  info "conda env already exists; reusing"
else
  conda create -y -n "$CONDA_ENV" python=3.6
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

PY="python"
PIP="pip"
info "Active python: $("$PY" --version 2>&1)"

# ---------------------------------------------------------------------------
# 2. Python packages
# ---------------------------------------------------------------------------
"$PIP" install --upgrade pip wheel

info "Installing tensorflow==$TF_VERSION, matplotlib, seaborn"
if ! "$PIP" install "tensorflow==$TF_VERSION"; then
  die "tensorflow==$TF_VERSION failed. Confirm the env is python 3.6 and, on arm64, that Rosetta is installed."
fi
"$PIP" install matplotlib seaborn

# ---------------------------------------------------------------------------
# 3. SUMO
# ---------------------------------------------------------------------------
if have sumo; then
  info "SUMO already installed: $(sumo --version | head -n1)"
else
  if [[ -n "$USE_TAP" ]]; then
    info "Tapping $USE_TAP"
    brew tap "$USE_TAP"
  fi
  info "Installing sumo via Homebrew"
  # Official formula in homebrew-core; falls back to tap only if core has none.
  if ! brew install sumo; then
    warn "brew install sumo failed. If your tap has a formula, retry with:"
    warn "  bash $0 --tap $USE_TAP"
    die  "SUMO installation failed."
  fi
fi

SUMO_HOME_DIR="$(brew --prefix sumo)/share/sumo"
[[ -d "$SUMO_HOME_DIR" ]] || die "SUMO_HOME not found at $SUMO_HOME_DIR"
export SUMO_HOME="$SUMO_HOME_DIR"
export PYTHONPATH="$SUMO_HOME/tools${PYTHONPATH:+:$PYTHONPATH}"
info "SUMO_HOME=$SUMO_HOME"

# ---------------------------------------------------------------------------
# 4. libproj compatibility (replaces the hardcoded ln -s)
# ---------------------------------------------------------------------------
# sumo is linked against whatever proj version was current when its bottle was
# built. If brew has a newer proj, `sumo` will fail with "Library not loaded".
# We inspect the binary, look for the missing dylib, and fall back to
# DYLD_FALLBACK_LIBRARY_PATH pointing at the installed proj lib dir — no
# symlinks written into Homebrew's opt/ directory.
resolve_proj() {
  local bin proj_lib missing have
  bin="$(command -v sumo || true)"
  [[ -n "$bin" ]] || return 0

  missing="$(otool -L "$bin" 2>/dev/null | awk '/libproj\..*dylib/ {print $1; exit}')"
  [[ -n "$missing" ]] || { info "sumo is not linked against libproj; skipping"; return 0; }

  proj_lib="$(brew --prefix proj 2>/dev/null || true)/lib"
  [[ -d "$proj_lib" ]] || { warn "proj not installed; install with: brew install proj"; return 0; }

  if [[ -f "$proj_lib/$(basename "$missing")" ]]; then
    info "libproj requirement already satisfied: $(basename "$missing")"
    return 0
  fi

  have="$(ls "$proj_lib"/libproj.*.dylib 2>/dev/null | head -n1 || true)"
  if [[ -z "$have" ]]; then
    warn "no libproj.*.dylib in $proj_lib; install proj manually."
    return 0
  fi

  warn "sumo wants $(basename "$missing") but proj provides $(basename "$have")"
  warn "Setting DYLD_FALLBACK_LIBRARY_PATH via an alias shim — not touching brew."
  export DYLD_FALLBACK_LIBRARY_PATH="$proj_lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
  export PROJ_COMPAT_MISSING="$missing"
  export PROJ_COMPAT_HAVE="$have"
}
resolve_proj

# ---------------------------------------------------------------------------
# 5. Optional GUI
# ---------------------------------------------------------------------------
if [[ "$WITH_GUI" -eq 1 ]]; then
  if [[ ! -d "/Applications/Utilities/XQuartz.app" ]]; then
    info "Installing XQuartz (needed for sumo-gui only)"
    brew install --cask xquartz
  else
    info "XQuartz already present"
  fi
fi

# ---------------------------------------------------------------------------
# 6. Persist environment variables
# ---------------------------------------------------------------------------
if [[ "$PERSIST" -eq 1 ]]; then
  info "Persisting SUMO_HOME / PYTHONPATH in shell rc files"
  for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
    touch "$rc"
    if grep -q '# >>> sumo env >>>' "$rc"; then
      info "  $rc already has the sentinel block; skipping"
      continue
    fi
    {
      echo ''
      echo '# >>> sumo env >>>'
      echo "export SUMO_HOME=\"$SUMO_HOME\""
      echo 'export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"'
      if [[ -n "${DYLD_FALLBACK_LIBRARY_PATH:-}" ]]; then
        echo "export DYLD_FALLBACK_LIBRARY_PATH=\"$DYLD_FALLBACK_LIBRARY_PATH\""
      fi
      echo '# <<< sumo env <<<'
    } >> "$rc"
    info "  wrote $rc"
  done
fi

# ---------------------------------------------------------------------------
# 7. Verify
# ---------------------------------------------------------------------------
info "Verifying"
"$PY" - <<'PYEOF'
import sys
import tensorflow as tf
print("python      :", sys.version.split()[0])
print("tensorflow  :", tf.__version__)
PYEOF

sumo --version | head -n1
echo "SUMO_HOME   : $SUMO_HOME"

"$PY" - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci, sumolib
print("traci/sumolib: ok")
PYEOF

if [[ -n "${PROJ_COMPAT_MISSING:-}" ]]; then
  warn "libproj mismatch was bridged at runtime. To remove it, either:"
  warn "  brew upgrade sumo      # rebuild against the current proj"
  warn "  brew install proj@<N>  # install the version sumo wants"
fi

info "Done. Activate in future shells with: conda activate $CONDA_ENV"
[[ "$PERSIST" -eq 1 ]] && info "Open a new terminal to pick up SUMO_HOME/PYTHONPATH."
