#!/usr/bin/env bash
# install_env.sh — set up TensorFlow 1.12 + SUMO for the deeprl traffic project.
#
# Usage:
#   bash install_env.sh                 # install into a fresh venv, persist env vars
#   bash install_env.sh --no-persist    # skip editing ~/.bashrc
#   bash install_env.sh --conda         # use conda env instead of venv
#
# The script is idempotent: re-running it will not break an existing install.

set -euo pipefail

# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------
PERSIST=1
USE_CONDA=0
VENV_DIR="${VENV_DIR:-$HOME/.venvs/tf112}"
CONDA_ENV="${CONDA_ENV:-tf112}"
TF_VERSION="${TF_VERSION:-1.12.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-persist) PERSIST=0; shift ;;
    --conda)      USE_CONDA=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
info()  { printf '\033[1;34m[info]\033[0m  %s\n' "$*"; }
warn()  { printf '\033[1;33m[warn]\033[0m  %s\n' "$*"; }
die()   { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

# --------------------------------------------------------------------------
# Pre-flight checks
# --------------------------------------------------------------------------
info "Checking operating system and prerequisites"

if ! have python3; then
  die "python3 not found. Install Python 3 first."
fi

PY_VER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
info "System python3 is $PY_VER"

# TensorFlow 1.12.0 ships wheels only for CPython 3.5 and 3.6 on Linux.
# If the system python is outside that range we must use conda (python=3.6)
# or a pre-built venv — we cannot pip-install into system python.
if [[ "$PY_VER" != "3.6" && "$PY_VER" != "3.5" ]]; then
  if [[ "$USE_CONDA" -eq 0 ]]; then
    warn "python3 is $PY_VER, but tensorflow==$TF_VERSION needs Python 3.5 or 3.6."
    warn "Re-running with --conda so a Python 3.6 environment is created."
    USE_CONDA=1
  fi
fi

if [[ "$USE_CONDA" -eq 1 ]] && ! have conda; then
  die "conda not found but --conda was requested. Install Miniconda first."
fi

if ! have sudo && [[ "$USE_CONDA" -eq 0 ]]; then
  die "sudo not found; cannot install SUMO via apt."
fi

# --------------------------------------------------------------------------
# 1. Python environment
# --------------------------------------------------------------------------
if [[ "$USE_CONDA" -eq 1 ]]; then
  info "Creating conda environment '$CONDA_ENV' with Python 3.6"
  if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    info "conda env '$CONDA_ENV' already exists; reusing"
  else
    conda create -y -n "$CONDA_ENV" python=3.6
  fi
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  PY="python"
  PIP="pip"
else
  info "Creating virtualenv '$VENV_DIR'"
  if [[ ! -d "$VENV_DIR" ]]; then
    python3 -m venv "$VENV_DIR"
  else
    info "virtualenv already exists; reusing"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  PY="python"
  PIP="pip"
fi

# --------------------------------------------------------------------------
# 2. Python packages
# --------------------------------------------------------------------------
info "Installing Python packages (tensorflow==$TF_VERSION, matplotlib, seaborn)"
"$PIP" install --upgrade pip wheel

# TensorFlow 1.12 fails on Python 3.7+; bail out with a clear message
# instead of letting pip emit "No matching distribution found".
if ! "$PIP" install "tensorflow==$TF_VERSION"; then
  die "Could not install tensorflow==$TF_VERSION. Verify the active python is 3.6."
fi

"$PIP" install matplotlib seaborn

# --------------------------------------------------------------------------
# 3. SUMO
# --------------------------------------------------------------------------
if have sumo; then
  info "SUMO already installed: $(sumo --version | head -n1)"
else
  info "Installing SUMO from the official PPA"
  sudo add-apt-repository -y ppa:sumo/stable
  sudo apt-get update
  if ! sudo apt-get install -y sumo sumo-tools sumo-doc; then
    warn "SUMO PPA install failed. On newer Ubuntu releases the PPA may not"
    warn "have packages for this distribution. Alternatives:"
    warn "  - open build service repo: https://download.opensuse.org/repositories/home:/behrisch/"
    warn "  - build from source:       https://sumo.dlr.de/docs/Installing/Linux_Build.html"
    die "SUMO installation failed."
  fi
fi

# --------------------------------------------------------------------------
# 4. Environment variables
# --------------------------------------------------------------------------
SUMO_HOME_DIR="/usr/share/sumo"
if [[ ! -d "$SUMO_HOME_DIR" ]]; then
  die "Expected SUMO_HOME=$SUMO_HOME_DIR to exist. Check the SUMO install path."
fi

export SUMO_HOME="$SUMO_HOME_DIR"
export PYTHONPATH="$SUMO_HOME/tools${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$PERSIST" -eq 1 ]]; then
  info "Persisting SUMO_HOME and PYTHONPATH in ~/.bashrc"
  # Use a sentinel block so re-running does not duplicate the exports.
  RC="$HOME/.bashrc"
  touch "$RC"
  if ! grep -q '# >>> sumo env >>>' "$RC"; then
    {
      echo ''
      echo '# >>> sumo env >>>'
      echo 'export SUMO_HOME=/usr/share/sumo'
      echo 'export PYTHONPATH=$SUMO_HOME/tools:$PYTHONPATH'
      echo '# <<< sumo env <<<'
    } >> "$RC"
  else
    info "SUMO exports already present in ~/.bashrc; skipping"
  fi
fi

# 
# 5. Verification
# 
info "Verifying installation"

"$PY" - <<'PYEOF'
import sys
import tensorflow as tf
print("python       :", sys.version.split()[0])
print("tensorflow   :", tf.__version__)
PYEOF

sumo --version | head -n1
echo "SUMO_HOME    : $SUMO_HOME"

"$PY" - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci, sumolib
print("traci/sumolib:", "ok")
PYEOF

info "Done."
if [[ "$USE_CONDA" -eq 1 ]]; then
  info "Activate the environment in future shells with: conda activate $CONDA_ENV"
else
  info "Activate the environment in future shells with: source $VENV_DIR/bin/activate"
fi
if [[ "$PERSIST" -eq 1 ]]; then
  info "Open a new terminal (or 'source ~/.bashrc') to pick up SUMO_HOME/PYTHONPATH."
fi
