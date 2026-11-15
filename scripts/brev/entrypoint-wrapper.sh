#!/usr/bin/env bash
# ==============================================================================
# Script: scripts/brev/entrypoint-wrapper.sh
# Purpose: Signal-safe execution wrapper for Brev GPU jobs matching Athena
#          SIGUSR1 graceful checkpoint semantics and activating the remote venv.
# ==============================================================================

set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_DIR:-/home/ubuntu/workspace}"
REPO_DIR="${BREV_REPO_DIR:-${WORKSPACE_ROOT}/diffusion-deep-dream-research}"
VENV_DIR="${BREV_VENV:-/home/ubuntu/.venv}"

export WORKSPACE_DIR="${WORKSPACE_ROOT}"
export BREV_DATA_ROOT="${BREV_DATA_ROOT:-${WORKSPACE_ROOT}/data}"
export BREV_HEARTBEAT_FILE="${BREV_HEARTBEAT_FILE:-${WORKSPACE_ROOT}/.heartbeat}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

if [ -f "${VENV_DIR}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

cd "${REPO_DIR}"

CHILD_PID=""

shutdown_handler() {
    local sig="$1"
    echo "[entrypoint-wrapper] Received ${sig}; forwarding gracefully to PID ${CHILD_PID:-none} and syncing disks..." >&2
    if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        kill -s "${sig}" "${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" || true
    fi
    sync || true
    exit 143
}

trap 'shutdown_handler USR1' SIGUSR1
trap 'shutdown_handler TERM' SIGTERM
trap 'shutdown_handler INT' SIGINT

if [ "$#" -eq 0 ]; then
    echo "Usage: entrypoint-wrapper.sh <command> [args...]" >&2
    exit 2
fi

"$@" &
CHILD_PID=$!

set +e
wait "${CHILD_PID}"
EXIT_CODE=$?
set -e

sync || true
exit "${EXIT_CODE}"
