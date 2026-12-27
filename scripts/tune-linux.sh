#!/usr/bin/env bash
# scripts/tune-linux.sh — Safe, reversible low-latency Linux tuning for NimbleChonk.
# Usage:
#   sudo ./scripts/tune-linux.sh            # Apply bounded limits, sysctl safety net, performance governor, IRQ steering
#   sudo ./scripts/tune-linux.sh --reset    # Restore balanced governor & remove NimbleChonk drop-in configs
set -euo pipefail

USER_NAME="${SUDO_USER:-$USER}"
MODE="apply"
if [[ "${1:-}" == "--reset" ]]; then
  MODE="reset"
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: sudo ./scripts/tune-linux.sh [--reset]"
  exit 0
fi

if [[ "$EUID" -ne 0 ]]; then
  echo "Please run with sudo: sudo $0 $*" >&2
  exit 1
fi

if [[ "$MODE" == "reset" ]]; then
  echo "==> Removing NimbleChonk system drop-ins..."
  rm -f /etc/security/limits.d/99-nimblechonk.conf \
        /etc/systemd/user.conf.d/99-nimblechonk.conf \
        /etc/sysctl.d/99-nimblechonk.conf
  sysctl -w kernel.sched_rt_runtime_us=950000 >/dev/null 2>&1 || true
  sysctl -w vm.vfs_cache_pressure=100 >/dev/null 2>&1 || true
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [[ -w "$g" ]] && echo powersave > "$g" 2>/dev/null || true
  done
  for e in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    [[ -w "$e" ]] && echo balance_performance > "$e" 2>/dev/null || true
  done
  echo "Restored balanced defaults."
  exit 0
fi

echo "==> Applying safe, bounded NimbleChonk Linux tuning for user '$USER_NAME'..."

# 1. Bounded PAM & systemd-user resource limits
#    - memlock capped at 4 GiB (hot KV/DeltaNet/PCIe staging only; never locks full 24 GiB expert pool!)
#    - rtprio capped at 20 (below kernel IRQ/watchdog threads for selective SCHED_FIFO io_uring reaper)
mkdir -p /etc/security/limits.d /etc/systemd/user.conf.d
cat > /etc/security/limits.d/99-nimblechonk.conf <<EOF
# NimbleChonk low-latency inference limits (safe, bounded)
${USER_NAME} soft memlock 4194304
${USER_NAME} hard memlock 4194304
${USER_NAME} soft rtprio 20
${USER_NAME} hard rtprio 20
${USER_NAME} soft nice -10
${USER_NAME} hard nice -10
${USER_NAME} soft nofile 65536
${USER_NAME} hard nofile 65536
EOF

cat > /etc/systemd/user.conf.d/99-nimblechonk.conf <<EOF
[Manager]
DefaultLimitMEMLOCK=4G
DefaultLimitRTPRIO=20
DefaultLimitNOFILE=65536
EOF

# 2. Sysctl RT safety cap & VFS metadata retention (leave vm.swappiness untouched for zram)
cat > /etc/sysctl.d/99-nimblechonk.conf <<EOF
# Guarantee RT threads can never starve desktop/Hyprland/OS (>100ms/s always reserved for normal tasks)
kernel.sched_rt_runtime_us = 900000
# Keep NVMe expert/Radix inode metadata hot
vm.vfs_cache_pressure = 50
EOF
sysctl --load=/etc/sysctl.d/99-nimblechonk.conf >/dev/null

# 3. CPU governor -> performance (eliminate frequency ramp-up jitter)
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [[ -w "$g" ]] && echo performance > "$g" 2>/dev/null || true
done

# 4. Detect physical core layout & steer non-NVMe/non-NVIDIA IRQs onto reserved OS cores (first 2 physical cores + SMT)
OS_CPUS=$(python3 - <<'PY'
import glob, os
cores = {}
for p in sorted(glob.glob('/sys/devices/system/cpu/cpu[0-9]*/topology/core_id')):
    cpu = int(os.path.basename(os.path.dirname(os.path.dirname(p)))[3:])
    cid = int(open(p).read().strip())
    cores.setdefault(cid, []).append(cpu)
phys = sorted(cores.keys())
keep = phys[:2] if len(phys) >= 4 else phys[:1]
cpus = sorted(c for cid in keep for c in cores[cid])
print(",".join(str(c) for c in cpus))
PY
)

moved=0
for irq_dir in /proc/irq/[0-9]*; do
  irq="${irq_dir##*/}"
  line=$(awk -v id="${irq}:" '$1 == id {print}' /proc/interrupts)
  [[ -z "$line" ]] && continue
  if echo "$line" | grep -Eiq 'nvme|nvidia|timer|rtc0|acpi|AMD-Vi'; then
    continue
  fi
  if [[ -w "$irq_dir/smp_affinity_list" ]]; then
    if echo "$OS_CPUS" > "$irq_dir/smp_affinity_list" 2>/dev/null; then
      moved=$((moved + 1))
    fi
  fi
done

echo "  [ok] limits.d & systemd user.conf.d: memlock=4G, rtprio=20, nice=-10, nofile=65536"
echo "  [ok] sysctl: sched_rt_runtime_us=900000, vfs_cache_pressure=50"
echo "  [ok] cpufreq governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
echo "  [ok] steered $moved non-NVMe/non-GPU IRQs to OS cores ($OS_CPUS)"
echo "Note: Open a new shell (or re-login) for PAM limits.d to apply to interactive sessions."
