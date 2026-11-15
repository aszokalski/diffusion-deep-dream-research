#!/usr/bin/env bash
# ==============================================================================
# Script: scripts/brev/brev-idle-watchdog.sh
# Purpose: Dual-layer idle-GPU watchdog to prevent cloud cost runaway on Brev.
# Policy: Powers off VM after N consecutive minutes (default 15) of idleness.
# Supports BREV_WATCHDOG_DRY_RUN=1 and BREV_WATCHDOG_MAX_LOOPS for simulation.
# ==============================================================================

set -u
set -o pipefail

IDLE_THRESHOLD_MINUTES="${IDLE_THRESHOLD_MINUTES:-15}"
CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-60}"
BOOT_GRACE_PERIOD_SECONDS="${BOOT_GRACE_PERIOD_SECONDS:-600}"
HEARTBEAT_MAX_AGE_SECONDS="${HEARTBEAT_MAX_AGE_SECONDS:-1200}"
GPU_UTIL_THRESHOLD="${GPU_UTIL_THRESHOLD:-5}"
NET_RX_THRESHOLD_BYTES_PER_SEC="${NET_RX_THRESHOLD_BYTES_PER_SEC:-10485760}"
NET_RX_SAMPLE_SECONDS="${NET_RX_SAMPLE_SECONDS:-1}"

WORKSPACE_DIR="${WORKSPACE_DIR:-/home/ubuntu/workspace}"
HEARTBEAT_FILE="${HEARTBEAT_FILE:-${WORKSPACE_DIR}/.heartbeat}"
PAUSE_SENTINEL="${PAUSE_SENTINEL:-${WORKSPACE_DIR}/.watchdog_pause}"
LOG_TAG="${LOG_TAG:-brev-idle-watchdog}"
LOG_FILE="${LOG_FILE:-/var/log/brev-idle-watchdog.log}"

NVIDIA_SMI_BIN="${NVIDIA_SMI_BIN:-nvidia-smi}"
WHO_BIN="${WHO_BIN:-who}"
PGREP_BIN="${PGREP_BIN:-pgrep}"
UPTIME_FILE="${UPTIME_FILE:-/proc/uptime}"
POWEROFF_CMD="${POWEROFF_CMD:-}"

BREV_WATCHDOG_DRY_RUN="${BREV_WATCHDOG_DRY_RUN:-0}"
BREV_WATCHDOG_MAX_LOOPS="${BREV_WATCHDOG_MAX_LOOPS:-0}"

IDLE_COUNTER=0

# Fall back to workspace log if /var/log is not writable (non-root container or macOS tests)
if ! touch "$LOG_FILE" 2>/dev/null; then
    mkdir -p "$WORKSPACE_DIR" 2>/dev/null || true
    LOG_FILE="${WORKSPACE_DIR}/brev-idle-watchdog.log"
fi

_emit_log() {
    local level="$1"
    local syslog_prio="$2"
    local msg="$3"
    local line
    line="[$(date '+%Y-%m-%d %H:%M:%S')] [${level}] ${msg}"
    if command -v logger >/dev/null 2>&1; then
        logger -t "${LOG_TAG}" -p "${syslog_prio}" "${msg}" 2>/dev/null || true
    fi
    echo "$line" | tee -a "$LOG_FILE" >/dev/null
    echo "$line"
}

log_info() { _emit_log "INFO" "user.info" "$1"; }
log_warn() { _emit_log "WARN" "user.warning" "$1"; }
log_crit() { _emit_log "CRITICAL" "user.crit" "$1"; }

check_uptime_grace() {
    if [ "$BOOT_GRACE_PERIOD_SECONDS" -le 0 ]; then
        return 1
    fi
    if [ ! -r "$UPTIME_FILE" ]; then
        return 1
    fi
    local uptime_sec
    uptime_sec=$(awk '{print int($1)}' "$UPTIME_FILE" 2>/dev/null || echo 0)
    if [ "${uptime_sec:-0}" -lt "$BOOT_GRACE_PERIOD_SECONDS" ]; then
        return 0
    fi
    return 1
}

check_pause_sentinel() {
    [ -f "$PAUSE_SENTINEL" ]
}

check_active_ssh() {
    if ! command -v "$WHO_BIN" >/dev/null 2>&1; then
        return 1
    fi
    if "$WHO_BIN" 2>/dev/null | grep -q 'pts/'; then
        return 0
    fi
    return 1
}

check_gpu_activity() {
    if ! command -v "$NVIDIA_SMI_BIN" >/dev/null 2>&1; then
        return 1
    fi
    # Query strictly compute utilization (utilization.gpu); static VRAM memory.used is excluded
    # so deadlocked processes holding GPU memory do not suppress idle auto-poweroff.
    local total_util
    total_util=$("$NVIDIA_SMI_BIN" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '{gsub(/,/, ""); s+=$1} END {print int(s)}')
    total_util=${total_util:-0}
    if [ "$total_util" -ge "$GPU_UTIL_THRESHOLD" ]; then
        return 0
    fi
    return 1
}

check_process_activity() {
    if ! command -v "$PGREP_BIN" >/dev/null 2>&1; then
        return 1
    fi
    local pattern="main\.py|run-stage1-baseline\.py|s0[0-6]_|train_sae|inspector\.py|gdown|hf_transfer"
    if "$PGREP_BIN" -f "$pattern" >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

get_heartbeat_age() {
    if [ ! -f "$HEARTBEAT_FILE" ]; then
        echo -1
        return 1
    fi
    local current_time last_mod
    current_time=$(date +%s)
    last_mod=$(stat -c %Y "$HEARTBEAT_FILE" 2>/dev/null || stat -f %m "$HEARTBEAT_FILE" 2>/dev/null || echo 0)
    echo $((current_time - last_mod))
    return 0
}

check_heartbeat_freshness() {
    local age
    if ! age=$(get_heartbeat_age); then
        return 1
    fi
    if [ "$age" -ge 0 ] && [ "$age" -le "$HEARTBEAT_MAX_AGE_SECONDS" ]; then
        return 0
    fi
    return 1
}

check_network_activity() {
    if [ "$NET_RX_SAMPLE_SECONDS" -le 0 ] || ! command -v ip >/dev/null 2>&1; then
        return 1
    fi
    local iface
    iface=$(ip route get 8.8.8.8 2>/dev/null | awk '{print $5; exit}')
    if [ -n "$iface" ] && [ -r "/sys/class/net/${iface}/statistics/rx_bytes" ]; then
        local rx1 rx2 rx_diff
        rx1=$(cat "/sys/class/net/${iface}/statistics/rx_bytes" 2>/dev/null || echo 0)
        sleep "$NET_RX_SAMPLE_SECONDS"
        rx2=$(cat "/sys/class/net/${iface}/statistics/rx_bytes" 2>/dev/null || echo 0)
        rx_diff=$(( (rx2 - rx1) / NET_RX_SAMPLE_SECONDS ))
        if [ "$rx_diff" -gt "$NET_RX_THRESHOLD_BYTES_PER_SEC" ]; then
            return 0
        fi
    fi
    return 1
}

execute_poweroff() {
    sync || true
    if [ "$BREV_WATCHDOG_DRY_RUN" = "1" ]; then
        log_crit "[DRY-RUN] Would execute poweroff now (idle_counter=${IDLE_COUNTER}/${IDLE_THRESHOLD_MINUTES})."
        return 0
    fi

    sleep 2
    if [ -n "$POWEROFF_CMD" ]; then
        eval "$POWEROFF_CMD"
    elif command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
        sudo systemctl poweroff --force || systemctl poweroff --force
    else
        sudo /sbin/poweroff || /sbin/poweroff || sudo shutdown -h now
    fi
}

log_info "Brev Idle-GPU Watchdog started. Policy: ${IDLE_THRESHOLD_MINUTES} min timeout, interval=${CHECK_INTERVAL_SECONDS}s, dry_run=${BREV_WATCHDOG_DRY_RUN}."

loop_idx=0
while true; do
    loop_idx=$((loop_idx + 1))

    if check_uptime_grace; then
        log_info "Boot grace period active (<${BOOT_GRACE_PERIOD_SECONDS}s). Resetting idle counter."
        IDLE_COUNTER=0
    elif check_pause_sentinel; then
        log_info "Pause sentinel detected (${PAUSE_SENTINEL}). Idle poweroff suppressed."
        IDLE_COUNTER=0
    else
        is_active=0
        reason=""

        if check_gpu_activity; then
            is_active=1
            reason="Active GPU compute kernels (utilization >= ${GPU_UTIL_THRESHOLD}%)"
        elif check_process_activity; then
            if check_heartbeat_freshness; then
                is_active=1
                reason="Active pipeline process with fresh heartbeat (<=${HEARTBEAT_MAX_AGE_SECONDS}s)"
            elif [ ! -f "$HEARTBEAT_FILE" ]; then
                is_active=1
                reason="Active pipeline/download process (awaiting initial heartbeat)"
            else
                hb_age=$(get_heartbeat_age || echo 999999)
                log_warn "Pipeline process detected with STALE heartbeat (${hb_age}s > ${HEARTBEAT_MAX_AGE_SECONDS}s) and GPU < ${GPU_UTIL_THRESHOLD}%! Deadlock suspected; counting toward idle timeout."
            fi
        elif check_network_activity; then
            is_active=1
            reason="High network RX I/O (> ${NET_RX_THRESHOLD_BYTES_PER_SEC} B/s)"
        elif check_active_ssh; then
            is_active=1
            reason="Active interactive SSH terminal (pts/)"
        fi

        if [ "$is_active" -eq 1 ]; then
            if [ "$IDLE_COUNTER" -gt 0 ]; then
                log_info "Activity resumed (${reason}). Resetting idle counter from ${IDLE_COUNTER} to 0."
            fi
            IDLE_COUNTER=0
        else
            IDLE_COUNTER=$((IDLE_COUNTER + 1))
            log_warn "System idle (${IDLE_COUNTER}/${IDLE_THRESHOLD_MINUTES} min): GPU < ${GPU_UTIL_THRESHOLD}%, no fresh heartbeat, no active SSH/transfer."

            if [ "$IDLE_COUNTER" -eq 10 ]; then
                if command -v wall >/dev/null 2>&1; then
                    wall "=== WARNING: Brev instance idle for 10 min. Auto-shutdown in 5 min. ===" 2>/dev/null || true
                fi
            fi

            if [ "$IDLE_COUNTER" -ge "$IDLE_THRESHOLD_MINUTES" ]; then
                log_crit "Idle threshold (${IDLE_THRESHOLD_MINUTES} min) reached. Executing poweroff sequence."
                if command -v wall >/dev/null 2>&1; then
                    wall "=== CRITICAL: Idle timeout reached. Powering off NOW. ===" 2>/dev/null || true
                fi
                execute_poweroff
                exit 0
            fi
        fi
    fi

    if [ "$BREV_WATCHDOG_MAX_LOOPS" -gt 0 ] && [ "$loop_idx" -ge "$BREV_WATCHDOG_MAX_LOOPS" ]; then
        log_info "Reached BREV_WATCHDOG_MAX_LOOPS=${BREV_WATCHDOG_MAX_LOOPS}; exiting cleanly (idle_counter=${IDLE_COUNTER})."
        exit 0
    fi

    if [ "$CHECK_INTERVAL_SECONDS" -gt 0 ]; then
        sleep "$CHECK_INTERVAL_SECONDS"
    fi
done
