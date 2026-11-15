#!/usr/bin/env bash
# ==============================================================================
# Script: scripts/brev/setup-brev-env.sh
# Purpose: Idempotent setup of Python 3.12 virtualenv, CUDA dependencies,
#          upstream SAeUron clone, persistent workspace, and idle watchdog.
# ==============================================================================

set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_DIR:-/home/ubuntu/workspace}"
REPO_DIR="${BREV_REPO_DIR:-${WORKSPACE_ROOT}/diffusion-deep-dream-research}"
VENV_DIR="${BREV_VENV:-/home/ubuntu/.venv}"
DATA_DIR="${BREV_DATA_ROOT:-${WORKSPACE_ROOT}/data}"
LOG_DIR="${WORKSPACE_ROOT}/logs"

if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
elif command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
else
    SUDO=""
fi

echo "=== [1/6] Creating persistent workspace directories under ${WORKSPACE_ROOT} ==="
mkdir -p "${DATA_DIR}/assets" "${DATA_DIR}/outputs" "${LOG_DIR}" "${REPO_DIR}"
cd "${REPO_DIR}"

echo "=== [2/6] Ensuring system packages & uv are installed ==="
if command -v apt-get >/dev/null 2>&1; then
    if ! command -v rsync >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
        ${SUDO} apt-get update -y
        ${SUDO} apt-get install -y git rsync curl tmux
    fi
fi

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

echo "=== [3/6] Provisioning Python 3.12 virtualenv at ${VENV_DIR} ==="
VENV_PARENT="$(dirname "${VENV_DIR}")"
mkdir -p "${VENV_PARENT}" 2>/dev/null || (${SUDO} mkdir -p "${VENV_PARENT}" && ${SUDO} chown "$(id -u):$(id -g)" "${VENV_PARENT}")
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    uv venv --python 3.12 "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "=== [4/6] Installing CUDA PyTorch, deduplicated pyproject dependencies, gdown & hf_transfer ==="
# Note: pyproject.toml currently lists torch-lucent twice (PyPI + git URL), which modern pip/uv
# rejects on direct `pip install -e .`. We extract and deduplicate dependencies and install the
# repo editable with `--no-deps`.
REQ_FILE="/tmp/brev_requirements.txt"
"${VENV_DIR}/bin/python" - <<'PY' > "${REQ_FILE}"
import tomllib
from pathlib import Path

data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
deps = data.get("project", {}).get("dependencies", [])
seen_torch_lucent = False
filtered = []
pins = {
    "gdown": "gdown>=6.5.0",
    "transformers": "transformers>=4.48,<5",
    "pandas": "pandas>=2.2,<3.0",
    "opencv-python": "opencv-python>=4.9,<5.0",
}
for dep in deps:
    norm = dep.strip()
    if norm.startswith("torch-lucent") and "git+" not in norm:
        continue
    if norm.startswith("torch-lucent") and "git+" in norm:
        if seen_torch_lucent:
            continue
        seen_torch_lucent = True
    filtered.append(pins.get(norm, norm))
for item in [
    "gdown>=6.5.0",
    "hf_transfer",
    "accelerate>=0.30.0",
    "huggingface_hub>=0.28,<1.0",
]:
    filtered.append(item)
print("\n".join(filtered))
PY

uv pip install --python "${VENV_DIR}/bin/python" -r "${REQ_FILE}"
uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_DIR}"
rm -f "${REQ_FILE}"

echo "=== [5/6] Ensuring upstream cywinski/SAeUron submodule is checked out ==="
if [ ! -d "${REPO_DIR}/submodules/SAeUron/.git" ]; then
    rm -rf "${REPO_DIR}/submodules/SAeUron"
    mkdir -p "${REPO_DIR}/submodules"
    git clone --depth 1 https://github.com/cywinski/SAeUron.git "${REPO_DIR}/submodules/SAeUron"
fi

echo "=== [6/6] Installing & starting Brev idle-GPU watchdog ==="
chmod +x "${REPO_DIR}/scripts/brev/"*.sh "${REPO_DIR}/scripts/brev/"*.py
if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
    ${SUDO} cp "${REPO_DIR}/scripts/brev/brev-idle-watchdog.sh" /usr/local/bin/brev-idle-watchdog.sh
    ${SUDO} chmod +x /usr/local/bin/brev-idle-watchdog.sh
    ${SUDO} cp "${REPO_DIR}/scripts/brev/brev-idle-watchdog.service" /etc/systemd/system/brev-idle-watchdog.service
    ${SUDO} systemctl daemon-reload
    ${SUDO} systemctl enable brev-idle-watchdog.service
    ${SUDO} systemctl restart brev-idle-watchdog.service
    ${SUDO} systemctl --no-pager status brev-idle-watchdog.service | head -n 15 || true
else
    PID_FILE="${LOG_DIR}/brev-idle-watchdog.pid"
    if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "Watchdog background daemon already running cleanly (PID $(cat "${PID_FILE}"))."
    else
        WORKSPACE_DIR="${WORKSPACE_ROOT}" \
            LOG_FILE="${LOG_DIR}/brev-idle-watchdog.log" \
            nohup "${REPO_DIR}/scripts/brev/brev-idle-watchdog.sh" \
            >"${LOG_DIR}/brev-idle-watchdog.out" 2>&1 &
        echo $! > "${PID_FILE}"
        echo "Started watchdog background daemon (PID $(cat "${PID_FILE}"))."
    fi
fi

echo "=== Diagnostics & Sanity Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
df -h "${WORKSPACE_ROOT}" || true
MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH="${REPO_DIR}" BREV_DATA_ROOT="${DATA_DIR}" \
    "${VENV_DIR}/bin/python" "${REPO_DIR}/main.py" stage=provision infrastructure=brev --cfg job >/dev/null
echo "Brev environment setup complete!"
