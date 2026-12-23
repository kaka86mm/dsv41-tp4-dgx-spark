#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-status}"
PROD_DIR="${PROD_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORKERS=(spark2 spark3 spark4)
FLEET_FILE="${FLEET:-$HOME/dsgb10/fleet.conf}"
if [ -f "$FLEET_FILE" ]; then
  _w=()
  for _r in 1 2 3; do
    _v=$(sed -n "s/^[[:space:]]*RANK${_r}_SSH=//p" "$FLEET_FILE" 2>/dev/null | head -n 1 | tr -d '\r' | sed -e 's/[[:space:]]*#.*$//' -e 's/[[:space:]]*$//')
    if [ -n "$_v" ]; then _w+=("$_v"); fi
  done
  if [ "${#_w[@]}" -eq 3 ]; then
    WORKERS=("${_w[@]}")
  else
    echo "WARNING: could not read 3 RANK*_SSH workers from $FLEET_FILE; using default worker list" >&2
  fi
fi

wait_workers() {
  local deadline=$(( $(date +%s) + 120 ))
  for h in "${WORKERS[@]}"; do
    while ! ssh -n -o BatchMode=yes -o ConnectTimeout=3 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$h" true 2>/dev/null; do
      if [ $(date +%s) -ge "$deadline" ]; then
        echo "ERROR: worker $h unreachable after 120s" >&2
        return 1
      fi
      sleep 2
    done
  done
}

tune_nodes() {
  local rc=0
  for h in local "${WORKERS[@]}"; do
    local cmd="timeout 5 sudo -n nvme set-feature /dev/nvme0 -f 0x0c -v 0 </dev/null >/dev/null 2>&1 || true; sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null"
    if [ "$h" = local ]; then
      bash -c "$cmd" || { echo "WARNING: tune_nodes failed on $h" >&2; rc=1; }
    else
      ssh -n -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$h" "$cmd" ||
        { echo "WARNING: tune_nodes failed on $h" >&2; rc=1; }
    fi
  done
  return "$rc"
}

sync_cfmlp() {
  [ "${CF_MLP_FILE:-}" = "none" ] && return 0
  local repo_root dst src h qdst qdir
  repo_root="$(cd "$PROD_DIR/../.." && pwd)"
  dst="${CF_MLP_FILE:-$HOME/dsgb10/cfmlp_1214_w1g.bin}"
  src="$dst"
  if [ ! -f "$src" ]; then
    if [ -z "${CF_MLP_FILE:-}" ] && [ -f "$repo_root/cfmlp_1214_w1g.bin" ]; then
      mkdir -p "$(dirname "$dst")"
      cp -f "$repo_root/cfmlp_1214_w1g.bin" "$dst"
      src="$dst"
    else
      return 0
    fi
  fi
  printf -v qdst '%q' "$dst"
  printf -v qdir '%q' "$(dirname "$dst")"
  for h in "${WORKERS[@]}"; do
    if ! ssh -n -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$h" "test -f $qdst" 2>/dev/null; then
      ssh -n -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$h" "mkdir -p $qdir" 2>/dev/null &&
        scp -q -o BatchMode=yes -o ConnectTimeout=10 "$src" "$h:$dst" ||
        echo "WARNING: could not sync $dst to $h (ensure all 4 ranks have the same CF_MLP_FILE or set CF_MLP_FILE=none)" >&2
    fi
  done
}

case "$ACTION" in
  start)
    wait_workers
    sync_cfmlp
    tune_nodes || echo "WARNING: tune_nodes had failures; continuing" >&2
    "$PROD_DIR/serve-prod.sh" start
    ;;
  restart)
    if ! "$PROD_DIR/serve-prod.sh" stop; then
      echo "ERROR: failed to stop service; not starting" >&2
      exit 1
    fi
    sleep 2
    wait_workers
    sync_cfmlp
    tune_nodes || echo "WARNING: tune_nodes had failures; continuing" >&2
    "$PROD_DIR/serve-prod.sh" start
    ;;
  switch)
    TARGET="${2:-}"
    FORCE="${3:-}"
    if [ "$TARGET" != "lossless" ] && [ "$TARGET" != "speed" ] && [ "$TARGET" != "balanced" ]; then
      echo "Usage: $0 switch {lossless|balanced|speed} [--force]" >&2
      exit 2
    fi
    if [ -n "$FORCE" ] && [ "$FORCE" != "--force" ]; then
      echo "ERROR: unrecognized switch argument '$FORCE'" >&2
      echo "Usage: $0 switch {lossless|balanced|speed} [--force]" >&2
      exit 2
    fi
    CUR="$(tr -d '[:space:]' < "$PROD_DIR/mode.conf" 2>/dev/null || true)"
    CUR="${CUR:-lossless}"
    if [ "$CUR" = "$TARGET" ] && [ -z "$FORCE" ] && "$PROD_DIR/serve-prod.sh" status >/dev/null 2>&1; then
      echo "Already in mode ${TARGET} (pass --force to restart & drop kept sessions)"
      exit 0
    fi
    echo "Switching mode: ${CUR} -> ${TARGET}"
    if ! wait_workers; then
      echo "ERROR: workers not ready; mode.conf left as ${CUR}" >&2
      exit 1
    fi
    if ! "$PROD_DIR/serve-prod.sh" stop; then
      echo "ERROR: failed to stop service; mode.conf left as ${CUR}" >&2
      exit 1
    fi
    "$PROD_DIR/serve-prod.sh" forget || true
    sleep 2
    sync_cfmlp
    tune_nodes || echo "WARNING: tune_nodes had failures; continuing" >&2
    printf '%s\n' "$TARGET" > "$PROD_DIR/mode.conf.tmp"
    mv -f "$PROD_DIR/mode.conf.tmp" "$PROD_DIR/mode.conf"
    if ! DSGB10_MODE="$TARGET" "$PROD_DIR/serve-prod.sh" start; then
      echo "ERROR: failed to start service in mode ${TARGET}; restoring mode ${CUR}" >&2
      printf '%s\n' "$CUR" > "$PROD_DIR/mode.conf.tmp"
      mv -f "$PROD_DIR/mode.conf.tmp" "$PROD_DIR/mode.conf"
      if ! "$PROD_DIR/serve-prod.sh" stop; then
        echo "ERROR: failed to stop partial ${TARGET} service during rollback; mode.conf restored to ${CUR}, rollback start not attempted" >&2
        exit 1
      fi
      if DSGB10_MODE="$CUR" "$PROD_DIR/serve-prod.sh" start; then
        echo "ERROR: failed to start service in mode ${TARGET}; rolled back to ${CUR} and restarted it" >&2
      else
        echo "ERROR: failed to start service in mode ${TARGET}; rollback start of ${CUR} also failed" >&2
      fi
      exit 1
    fi
    echo "Active mode: $(cat "$PROD_DIR/mode.conf")"
    ;;
  mode)
    CUR="$(tr -d '[:space:]' < "$PROD_DIR/mode.conf" 2>/dev/null || true)"
    printf '%s\n' "${CUR:-lossless}"
    ;;
  stop|forget)
    shift
    "$PROD_DIR/serve-prod.sh" "$ACTION" "$@"
    ;;
  status)
    CUR="$(tr -d '[:space:]' < "$PROD_DIR/mode.conf" 2>/dev/null || true)"
    echo "mode: ${CUR:-lossless}"
    "$PROD_DIR/serve-prod.sh" status
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|mode|forget|switch <lossless|balanced|speed> [--force]}" >&2
    exit 2
    ;;
esac
