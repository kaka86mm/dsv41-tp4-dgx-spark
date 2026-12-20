#!/bin/bash
# Configure or teardown ConnectX-7 hardware NIC hairpin forwarding on a 4x DGX Spark ring
# to enable direct 1-hop opposite-rank RoCE v2 RDMA (DSGB10_RING_DIRECT=3 + DSGB10_RING_RSBAL=1)
# at ~2.3 us 2-hop latency, 13.0 GB/s per domain, and 0% CPU relay overhead.
#
# Architecture:
#   1. Sender NIC RDMA-TX steering (cx7_tx_tag, MLX5DV_FLOW_TABLE_TYPE_RDMA_TX) tags outgoing
#      opposite-rank RoCE v2 packets (UDP/4791 -> opposite rank IP) with EtherType 0x88b5.
#   2. Transit NIC bypasses RDMA RX steering (non-0x0800), matches `tc flower skip_sw protocol 0x88b5`,
#      restores EtherType 0x0800 + rewrites L2 MACs in ASIC hardware, and redirects via the
#      8192-deep ConnectX-7 hardware hairpin queue out the sibling port (0 software packets).
#   3. Receiver NIC gets standard 0x0800 RoCE v2 packets directly into its opposite-rank QP.
#
# Prerequisites (install under /opt/dsgb10-hairpin/ on each Spark):
#   - Generate hairpin.conf via: bash networking/generate-hairpin-conf.sh ./fleet.conf
#   - Compile cx7_tx_tag via:    gcc -O2 -Wall cx7_tx_tag.c -o cx7_tx_tag -libverbs -lmlx5
#
# Usage (WITH sudo on EACH of the 4 Sparks):
#   sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh up
#   sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh status
#   sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh down

set -euo pipefail

ACTION="${1:-}"
HOST="$(hostname -s)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONF_FILE="${HAIRPIN_CONF:-$SCRIPT_DIR/hairpin.conf}"
TX_TAG_BIN="${TX_TAG_BIN:-$SCRIPT_DIR/cx7_tx_tag}"
PID_FILE="/run/cx7_tx_tag.pid"
LOG_FILE="/run/cx7_tx_tag.log"

if [ ! -f "$CONF_FILE" ]; then
  echo "[$HOST] ERROR: $CONF_FILE not found."
  echo "Run: bash networking/generate-hairpin-conf.sh ./fleet.conf"
  exit 1
fi

# shellcheck disable=SC1090
source "$CONF_FILE"

tx_tag_systemd() {
  systemctl cat cx7-tx-tag.service >/dev/null 2>&1 || [ -f /etc/systemd/system/cx7-tx-tag.service ]
}

add_hairpin_pair() {
  local in_dev="$1" out_dev="$2" new_smac="$3" new_dmac="$4"
  tc qdisc replace dev "$in_dev" ingress 2>/dev/null || true
  tc qdisc replace dev "$out_dev" ingress 2>/dev/null || true
  ethtool -K "$in_dev" hw-tc-offload on >/dev/null
  ethtool -K "$out_dev" hw-tc-offload on >/dev/null
  # Match TX-tagged 0x88b5 packets, restore IPv4 EtherType 0x0800 + rewrite L2 MACs, hairpin in ASIC
  tc filter add dev "$in_dev" ingress protocol 0x88b5 pref 100 flower skip_sw \
    action pedit ex munge eth type set 0x0800 munge eth dst set "$new_dmac" munge eth src set "$new_smac" pipe \
    action mirred egress redirect dev "$out_dev"
}

bump_hairpin_queues() {
  local reloaded=0
  for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
    cur=$(devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
      | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}' || echo "")
    if [ -n "$cur" ] && [ "$cur" -lt 8192 ] 2>/dev/null; then
      echo "[$HOST] Setting $pci hairpin_queue_size=8192 (was $cur) and reiniting driver..."
      devlink dev param set "$pci" name hairpin_queue_size value 8192 cmode driverinit
      devlink dev reload "$pci" action driver_reinit
      reloaded=1
    fi
  done
  if [ "$reloaded" -eq 1 ]; then
    echo "[$HOST] Waiting for all 4 ring interfaces (IPv4) and 4 IB devices after reload..."
    ok=0
    for _ in $(seq 1 60); do
      ok=1
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        ip -4 addr show dev "$dev" 2>/dev/null | grep -q "inet " || ok=0
      done
      for ib in "$IB_D0_F0" "$IB_D0_F1" "$IB_D1_F0" "$IB_D1_F1"; do
        if [ ! -d "/sys/class/infiniband/$ib" ] && ! ibv_devinfo -d "$ib" >/dev/null 2>&1; then
          ok=0
        fi
      done
      [ "$ok" -eq 1 ] && break
      sleep 0.5
    done
    if [ "$ok" -ne 1 ]; then
      echo "[$HOST] ERROR: timeout (30s) waiting for ring interfaces (IPv4) and IB devices after hairpin_queue_size reload:" >&2
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        ip -4 addr show dev "$dev" 2>/dev/null | grep -q "inet " || echo "  $dev: no IPv4 address" >&2
      done
      for ib in "$IB_D0_F0" "$IB_D0_F1" "$IB_D1_F0" "$IB_D1_F1"; do
        { [ -d "/sys/class/infiniband/$ib" ] || ibv_devinfo -d "$ib" >/dev/null 2>&1; } || echo "  $ib: IB device missing" >&2
      done
      exit 1
    fi
    carrier_wait="${HAIRPIN_CARRIER_WAIT_S:-60}"
    echo "[$HOST] Waiting up to ${carrier_wait}s for all 4 carriers up and 4 IB ports ACTIVE..."
    ok=0
    for _ in $(seq 1 $((carrier_wait * 2))); do
      ok=1
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        [ "$(cat "/sys/class/net/$dev/carrier" 2>/dev/null || echo 0)" = 1 ] || ok=0
      done
      for ib in "$IB_D0_F0" "$IB_D0_F1" "$IB_D1_F0" "$IB_D1_F1"; do
        ib_port_active "$ib" || ok=0
      done
      [ "$ok" -eq 1 ] && break
      sleep 0.5
    done
    if [ "$ok" -ne 1 ]; then
      echo "[$HOST] WARNING: timeout (${carrier_wait}s) waiting for carriers/IB ACTIVE after hairpin_queue_size reload; continuing:" >&2
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        [ "$(cat "/sys/class/net/$dev/carrier" 2>/dev/null || echo 0)" = 1 ] || echo "  $dev: carrier down" >&2
      done
      for ib in "$IB_D0_F0" "$IB_D0_F1" "$IB_D1_F0" "$IB_D1_F1"; do
        ib_port_active "$ib" || echo "  $ib: port 1 not ACTIVE" >&2
      done
    fi
    # NetworkManager may have flushed routes while the driver reinitialised: re-apply them now
    # that IPv4/carrier are stable.
    apply_routes
  fi
}

ib_port_active() {
  local ib="$1" st
  if [ -r "/sys/class/infiniband/$ib/ports/1/state" ]; then
    st=$(cat "/sys/class/infiniband/$ib/ports/1/state" 2>/dev/null || echo "")
    [[ "$st" == *ACTIVE* ]]
  else
    ibv_devinfo -d "$ib" 2>/dev/null | grep -q "state:.*ACTIVE"
  fi
}

set_host_params() {
  case "$HOST" in
    "$R0_HOST")
      # Rank 0 <-> Rank 2 (D0 via R1, D1 via R3); Rank 0 hairpins R1 <-> R3 on D1
      ROUTE_IPS=("$R2_D0_F1_IP" "$R2_D1_F0_IP")
      ROUTE_VIAS=("$R1_D0_F1_IP" "$R3_D1_F0_IP")
      ROUTE_DEVS=("$D0_F0" "$D1_F1")
      ROUTE_SRCS=("$R0_D0_F0_IP" "$R0_D1_F1_IP")
      INGRESS_DEVS=("$D1_F0" "$D1_F1")
      TX_TAG_ARGS=("${IB_D0_F0}:${R2_D0_F1_IP}" "${IB_D1_F1}:${R2_D1_F0_IP}")
      ;;
    "$R1_HOST")
      # Rank 1 <-> Rank 3 (D0 via R2, D1 via R0); Rank 1 hairpins R0 <-> R2 on D0
      ROUTE_IPS=("$R3_D0_F1_IP" "$R3_D1_F0_IP")
      ROUTE_VIAS=("$R2_D0_F1_IP" "$R0_D1_F0_IP")
      ROUTE_DEVS=("$D0_F0" "$D1_F1")
      ROUTE_SRCS=("$R1_D0_F0_IP" "$R1_D1_F1_IP")
      INGRESS_DEVS=("$D0_F1" "$D0_F0")
      TX_TAG_ARGS=("${IB_D0_F0}:${R3_D0_F1_IP}" "${IB_D1_F1}:${R3_D1_F0_IP}")
      ;;
    "$R2_HOST")
      # Rank 2 <-> Rank 0 (D0 via R1, D1 via R3); Rank 2 hairpins R1 <-> R3 on D0
      ROUTE_IPS=("$R0_D0_F0_IP" "$R0_D1_F1_IP")
      ROUTE_VIAS=("$R1_D0_F0_IP" "$R3_D1_F1_IP")
      ROUTE_DEVS=("$D0_F1" "$D1_F0")
      ROUTE_SRCS=("$R2_D0_F1_IP" "$R2_D1_F0_IP")
      INGRESS_DEVS=("$D0_F1" "$D0_F0")
      TX_TAG_ARGS=("${IB_D0_F1}:${R0_D0_F0_IP}" "${IB_D1_F0}:${R0_D1_F1_IP}")
      ;;
    "$R3_HOST")
      # Rank 3 <-> Rank 1 (D0 via R2, D1 via R0); Rank 3 hairpins R0 <-> R2 on D1
      ROUTE_IPS=("$R1_D0_F0_IP" "$R1_D1_F1_IP")
      ROUTE_VIAS=("$R2_D0_F0_IP" "$R0_D1_F1_IP")
      ROUTE_DEVS=("$D0_F1" "$D1_F0")
      ROUTE_SRCS=("$R3_D0_F1_IP" "$R3_D1_F0_IP")
      INGRESS_DEVS=("$D1_F0" "$D1_F1")
      TX_TAG_ARGS=("${IB_D0_F1}:${R1_D0_F0_IP}" "${IB_D1_F0}:${R1_D1_F1_IP}")
      ;;
    *)
      echo "Unknown host: $HOST (expected one of: $R0_HOST $R1_HOST $R2_HOST $R3_HOST)" >&2
      exit 2
      ;;
  esac
}

apply_routes() {
  local attempt ok i deadline=$(( $(date +%s) + ${HAIRPIN_ROUTE_WAIT_S:-60} ))
  while :; do
    ok=1
    for i in 0 1; do
      if ! ip route replace "${ROUTE_IPS[$i]}/32" via "${ROUTE_VIAS[$i]}" dev "${ROUTE_DEVS[$i]}" src "${ROUTE_SRCS[$i]}" 2>/dev/null; then
        ok=0
      fi
    done
    [ "$ok" -eq 1 ] && return 0
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "[$HOST] ERROR: failed to install hairpin /32 routes after ${HAIRPIN_ROUTE_WAIT_S:-60}s (NetworkManager/link still coming up?)" >&2
      for i in 0 1; do
        echo "  expected: ${ROUTE_IPS[$i]}/32 via ${ROUTE_VIAS[$i]} dev ${ROUTE_DEVS[$i]} src ${ROUTE_SRCS[$i]}" >&2
      done
      return 1
    fi
    sleep 0.5
  done
}

do_up_net() {
  if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
  set_host_params
  sysctl -qw net.ipv4.ip_forward=1
  sysctl -qw net.ipv4.conf.all.rp_filter=0
  sysctl -qw net.ipv4.conf.default.rp_filter=0
  for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
    sysctl -qw "net.ipv4.conf.${dev}.rp_filter=0"
  done
  bump_hairpin_queues
  sysctl -qw net.ipv4.ip_forward=1
  sysctl -qw net.ipv4.conf.all.rp_filter=0
  sysctl -qw net.ipv4.conf.default.rp_filter=0
  for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
    sysctl -qw "net.ipv4.conf.${dev}.rp_filter=0"
  done
  clear_tc
  apply_routes
  case "$HOST" in
    "$R0_HOST")
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R0_D1_F1_MAC" "$R3_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R0_D1_F0_MAC" "$R1_D1_F1_MAC"
      ;;
    "$R1_HOST")
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R1_D0_F0_MAC" "$R2_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R1_D0_F1_MAC" "$R0_D0_F0_MAC"
      ;;
    "$R2_HOST")
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R2_D0_F0_MAC" "$R3_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R2_D0_F1_MAC" "$R1_D0_F0_MAC"
      ;;
    "$R3_HOST")
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R3_D1_F1_MAC" "$R2_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R3_D1_F0_MAC" "$R0_D1_F1_MAC"
      ;;
  esac
}

stop_tx_tag() {
  local pid="" i
  if [ -f "$PID_FILE" ]; then
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
  fi
  if [ -n "$pid" ] && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 50); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[$HOST] cx7_tx_tag pid $pid did not exit in 5s; SIGKILL" >&2
      kill -KILL "$pid" 2>/dev/null || true
      for i in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
      done
    fi
  fi
  rm -f "$PID_FILE"
  # Also stop any stray instance that was not tracked by PID_FILE, waiting for it to exit cleanly.
  if pgrep -x cx7_tx_tag >/dev/null 2>&1; then
    pkill -TERM -x cx7_tx_tag 2>/dev/null || true
    for i in $(seq 1 50); do
      pgrep -x cx7_tx_tag >/dev/null 2>&1 || break
      sleep 0.1
    done
    if pgrep -x cx7_tx_tag >/dev/null 2>&1; then
      pkill -KILL -x cx7_tx_tag 2>/dev/null || true
    fi
  fi
}

do_down_net() {
  if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
  clear_tc
  for ip in \
    "$R0_D0_F0_IP" "$R0_D1_F1_IP" "$R1_D0_F0_IP" "$R1_D1_F1_IP" \
    "$R2_D0_F1_IP" "$R2_D1_F0_IP" "$R3_D0_F1_IP" "$R3_D1_F0_IP"; do
    ip route del "${ip}/32" 2>/dev/null || true
  done
}

start_tx_tag() {
  stop_tx_tag
  if [ ! -x "$TX_TAG_BIN" ]; then
    echo "[$HOST] ERROR: $TX_TAG_BIN missing; compile cx7_tx_tag.c first"
    exit 1
  fi
  nohup "$TX_TAG_BIN" "$@" >"$LOG_FILE" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
  sleep 0.3
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[$HOST] ERROR: cx7_tx_tag failed to start:"
    cat "$LOG_FILE"
    exit 1
  fi
  cat "$LOG_FILE"
}

clear_tc() {
  for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
    tc filter del dev "$dev" ingress pref 100 2>/dev/null || true
  done
}

case "$ACTION" in
  up-net)
    do_up_net
    echo "[$HOST] Hardware ConnectX-7 hairpin UP (net)"
    ;;
  exec-tx-tag)
    set_host_params
    if [ ! -x "$TX_TAG_BIN" ]; then
      echo "[$HOST] ERROR: $TX_TAG_BIN missing; compile cx7_tx_tag.c first" >&2
      exit 1
    fi
    exec "$TX_TAG_BIN" "${TX_TAG_ARGS[@]}"
    ;;
  verify)
    set_host_params
    bad=0
    if tx_tag_systemd; then
      if ! systemctl is-active --quiet cx7-tx-tag.service 2>/dev/null || ! pgrep -x cx7_tx_tag >/dev/null; then
        echo "[$HOST] missing: cx7-tx-tag.service / cx7_tx_tag not running" >&2
        bad=1
      fi
    elif ! pgrep -x cx7_tx_tag >/dev/null; then
      echo "[$HOST] missing: cx7_tx_tag process not running" >&2
      bad=1
    fi
    if [ "$(cat /proc/sys/net/ipv4/ip_forward 2>/dev/null || echo 0)" != 1 ]; then
      echo "[$HOST] missing: net.ipv4.ip_forward != 1" >&2
      bad=1
    fi
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      if [ "$(cat "/proc/sys/net/ipv4/conf/$dev/rp_filter" 2>/dev/null || echo 1)" != 0 ]; then
        echo "[$HOST] missing: net.ipv4.conf.$dev.rp_filter != 0" >&2
        bad=1
      fi
    done
    for i in 0 1; do
      rline=$(ip -4 route show "${ROUTE_IPS[$i]}/32" 2>/dev/null || true)
      if [ -z "$rline" ] || ! grep -F "via ${ROUTE_VIAS[$i]} dev ${ROUTE_DEVS[$i]}" <<< "$rline" >/dev/null; then
        echo "[$HOST] missing: route ${ROUTE_IPS[$i]}/32 via ${ROUTE_VIAS[$i]} dev ${ROUTE_DEVS[$i]}" >&2
        bad=1
      else
        if grep -qw "linkdown" <<< "$rline"; then
          echo "[$HOST] bad: route ${ROUTE_IPS[$i]}/32 is linkdown" >&2
          bad=1
        fi
        if [ -n "${ROUTE_SRCS[$i]:-}" ] && ! grep -F "src ${ROUTE_SRCS[$i]}" <<< "$rline" >/dev/null; then
          echo "[$HOST] bad: route ${ROUTE_IPS[$i]}/32 lacks src ${ROUTE_SRCS[$i]}" >&2
          bad=1
        fi
      fi
    done
    for dev in "${INGRESS_DEVS[@]}"; do
      out=$(tc -s filter show dev "$dev" ingress 2>/dev/null || true)
      if [[ "$out" != *88b5* ]] || ! grep -qw 'in_hw' <<< "$out"; then
        echo "[$HOST] missing: ingress tc flower 0x88b5 in_hw on $dev" >&2
        bad=1
      fi
    done
    expected_q=${HAIRPIN_QUEUE_SIZE_EXPECTED:-8192}
    for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
      cur=$(devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
        | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}' || true)
      if [ -z "$cur" ] || ! [[ "$cur" =~ ^[0-9]+$ ]] || [ "$cur" -lt "$expected_q" ]; then
        echo "[$HOST] missing: $pci hairpin_queue_size=${cur:-?} (expected >= $expected_q)" >&2
        bad=1
      fi
    done
    [ "$bad" -eq 0 ] || exit 1
    exit 0
    ;;
  up)
    if tx_tag_systemd; then
      # Run up-net once: if cx7-hairpin is already active we run it directly (restarting the tagger
      # then cannot trigger it again); if it is inactive, let systemd's hairpin restart run it once.
      if systemctl is-active --quiet cx7-hairpin.service 2>/dev/null; then
        do_up_net
        systemctl restart cx7-tx-tag.service
      else
        systemctl restart cx7-hairpin.service
        systemctl restart cx7-tx-tag.service
      fi
    else
      do_up_net
      start_tx_tag "${TX_TAG_ARGS[@]}"
    fi
    echo "[$HOST] Hardware ConnectX-7 hairpin UP"
    ;;
  down)
    if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
    if systemctl is-active --quiet cx7-tx-tag.service 2>/dev/null; then
      systemctl stop cx7-tx-tag.service || true
    fi
    stop_tx_tag
    do_down_net
    echo "[$HOST] Hardware ConnectX-7 hairpin rules, TX tagger, and host routes removed"
    ;;
  down-net)
    do_down_net
    echo "[$HOST] Hardware ConnectX-7 hairpin rules and host routes removed"
    ;;
  status)
    echo "=== [$HOST] cx7_tx_tag daemon ==="
    if pgrep -x cx7_tx_tag >/dev/null; then
      echo "running (pid $(pgrep -x cx7_tx_tag | tr '\n' ' ' | sed 's/ $//'))"
      cat "$LOG_FILE" 2>/dev/null || true
    elif [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PID_FILE"))"
      cat "$LOG_FILE" 2>/dev/null || true
    else
      echo "NOT running"
    fi
    echo "=== [$HOST] Hardware tc flower hairpin filters ==="
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      out=$(tc -s filter show dev "$dev" ingress 2>/dev/null || true)
      if [ -n "$out" ]; then
        echo "--- $dev ---"
        echo "$out" | grep -E "eth_type|in_hw|pedit|mirred|Sent " || true
      fi
    done
    echo "=== [$HOST] opposite-rank routes ==="
    ip -4 route show | grep " via " || true
    echo "=== [$HOST] hairpin_queue_size ==="
    for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
      echo -n "$pci: "
      devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
        | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}' || true
    done
    ;;
  *)
    echo "Usage: sudo bash $0 {up|up-net|exec-tx-tag|down|down-net|status|verify}"
    exit 2
    ;;
esac
