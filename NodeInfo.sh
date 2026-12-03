#!/bin/bash
# =============================================================================
#  NodeInfo.sh: record the CPU details of each compute node used so far.
#  Submits ONE small job per node (whole node, 24 cores, ~1 min of run time).
#  Run it on the login node from the project root (don't bsub it):
#      ./NodeInfo.sh                       # the six nodes used so far (below)
#      ./NodeInfo.sh n-62-21-75 n-62-21-48 # only some
#      ./NodeInfo.sh --list                # print every node of the queue, submit nothing
#      ./NodeInfo.sh --all                 # every node of the queue (one job each)
#  QUEUE=other ./NodeInfo.sh --list looks at another queue (default hpcintro).
#  Output: node_info/<host>_<jobid>.out. When all jobs are done:
#      grep -h '^SUMMARY' node_info/*.out | column -t
#
#  Each job records: lscpu, the frequency driver / governor / turbo setting,
#  the clock of every core idle and with every core busy (10 s of spinning
#  loops), memory and NUMA layout, kernel, load and the busiest processes.
#  The clock under load is the number that matters: n-62-21-75 ran the kernel
#  ~11 % faster, and the idle snapshot suggested Turbo Boost.
# =============================================================================

QUEUE=${QUEUE:-hpcintro}

queue_hosts() {   # every host the queue can run on, one per line, with its LSF status
    # "HOSTS:" in bqueues -l lists host names and/or host groups ("group/" or "all");
    # bhosts expands a group name to its member hosts.
    local tokens
    tokens=$(bqueues -l "$QUEUE" | awk '/^HOSTS:/ {for (i = 2; i <= NF; i++) print $i}')
    if [ -z "$tokens" ] || echo "$tokens" | grep -qx 'all'; then
        bhosts -w | awk 'NR > 1 {print $1, $2}'
    else
        for t in $tokens; do
            t=${t%/}                              # "group/" -> "group"
            t=${t%+*}                             # "host+2" (preference) -> "host"
            bhosts -w "$t" 2>/dev/null | awk 'NR > 1 {print $1, $2}'
        done
    fi | sort -u
}

case "$1" in
    --list)
        echo "Hosts of queue ${QUEUE} (name, LSF status; ok/closed_Full can run jobs, unavail/closed_Adm can't):"
        queue_hosts | column -t
        exit 0 ;;
    --all)
        mapfile -t NODES < <(queue_hosts | awk '$2 == "ok" || $2 == "closed_Full" {print $1}')
        echo "Queue ${QUEUE}: ${#NODES[@]} usable host(s): ${NODES[*]}"
        if [ ${#NODES[@]} -eq 0 ]; then echo "No hosts found; try --list."; exit 1; fi
        read -r -p "Submit one whole-node job to each? [y/N] " answer
        [ "$answer" = "y" ] || exit 0 ;;
    *)
        NODES=("$@") ;;
esac
if [ ${#NODES[@]} -eq 0 ]; then
    NODES=(n-62-21-46 n-62-21-47 n-62-21-48 n-62-21-75 n-62-21-76 n-62-21-77)
fi
mkdir -p node_info

for host in "${NODES[@]}"; do
    bsub -J "nodeinfo_${host}" -q "${QUEUE}" -m "${host}" -n 24 -R "span[hosts=1]" \
         -R "rusage[mem=256MB]" -W 0:10 \
         -o "node_info/${host}_%J.out" -e "node_info/${host}_%J.err" <<'EOF'
#!/bin/bash
mhz_stats() {   # one line: number of cpus, min / mean / max of "cpu MHz"
    grep '^cpu MHz' /proc/cpuinfo | awk '{s += $4; if (n == 0 || $4 < lo) lo = $4; if ($4 > hi) hi = $4; n++}
        END {printf "%d cpus  min %.0f  mean %.0f  max %.0f MHz\n", n, lo, s / n, hi}'
}
mhz_list() {    # every core's clock on one line
    grep '^cpu MHz' /proc/cpuinfo | awk '{printf "%.0f ", $4} END {print ""}'
}
sysval() { cat "$1" 2>/dev/null || echo "n/a"; }

echo "=== host $(hostname)   job ${LSB_JOBID}   $(date)"
echo "=== kernel: $(uname -r)"
echo "=== uptime / load: $(uptime)"

echo; echo "=== lscpu"
lscpu

echo; echo "=== core / socket / NUMA map"
lscpu -e=CPU,CORE,SOCKET,NODE,MAXMHZ,MINMHZ 2>/dev/null || lscpu -e
echo; numactl --hardware 2>/dev/null || echo "(numactl not available)"

echo; echo "=== frequency control"
cpufreq=/sys/devices/system/cpu/cpu0/cpufreq
echo "scaling_driver    $(sysval $cpufreq/scaling_driver)"
echo "scaling_governor  $(sysval $cpufreq/scaling_governor)"
echo "scaling_min_freq  $(sysval $cpufreq/scaling_min_freq) kHz"
echo "scaling_max_freq  $(sysval $cpufreq/scaling_max_freq) kHz"
echo "cpuinfo_max_freq  $(sysval $cpufreq/cpuinfo_max_freq) kHz"
echo "intel_pstate no_turbo  $(sysval /sys/devices/system/cpu/intel_pstate/no_turbo)   (0 = turbo allowed)"
echo "cpufreq boost          $(sysval /sys/devices/system/cpu/cpufreq/boost)   (1 = turbo allowed)"
echo "SMT active             $(sysval /sys/devices/system/cpu/smt/active)"
echo "governors over all cpus:"
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c

echo; echo "=== memory"
free -g

echo; echo "=== busiest processes before the test (other jobs, daemons)"
ps -eo pid,user,pcpu,pmem,etime,comm --sort=-pcpu | head -15

echo; echo "=== clock, idle"
idle=$(mhz_stats); echo "$idle"; mhz_list

ncpu=$(nproc)
echo; echo "=== clock, all ${ncpu} allowed cpus busy (spinning loops, 10 s)"
pids=()
for i in $(seq 1 "$ncpu"); do
    sh -c 'while :; do :; done' &
    pids+=($!)
done
sleep 5
echo "after 5 s:  $(mhz_stats)"; mhz_list
sleep 5
load=$(mhz_stats)
echo "after 10 s: $load"; mhz_list
kill "${pids[@]}" 2>/dev/null
wait 2>/dev/null

model=$(lscpu | awk -F: '/Model name/ {gsub(/^ +/, "", $2); print $2}' | tr ' ' '_')
gov=$(sysval /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
noturbo=$(sysval /sys/devices/system/cpu/intel_pstate/no_turbo)
echo
echo "SUMMARY host $(hostname -s) model ${model} governor ${gov} no_turbo ${noturbo} idle_mean $(echo "$idle" | awk '{print $6}') load_min $(echo "$load" | awk '{print $4}') load_mean $(echo "$load" | awk '{print $6}') load_max $(echo "$load" | awk '{print $8}')"
EOF
done

echo "Submitted ${#NODES[@]} job(s). Check with: bjobs -w | grep nodeinfo"
echo "If a job stays PEND, 'bjobs -p <jobid>' says why (node busy, or not in the hpcintro queue)."