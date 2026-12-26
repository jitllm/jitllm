#!/usr/bin/env bash
# Compare jitllm against a baseline engine, or one jitllm against another, on
# one card and one prompt, PAIRED and INTERLEAVED, and report the median of
# per-pair ratios with its IQR, for prefill and for decode (AGENTS.md RULE 1,
# 2). A row against any baseline but the one scripts/vs-llamacpp.sh runs comes
# from this script.
#
#   JITLLM_BIN=./jitllm JITLLM_PATH=model.jlm JITLLM_VS_BASELINE=./baseline-run \
#     JITLLM_VS_PROMPTS=prompts JITLLM_VS_GPU=0 scripts/vs-baseline.sh d32k 10
#
# It is scripts/vs-llamacpp.sh's discipline carried to a baseline that cannot be
# driven in process: ABBA rounds, a process per sample, the A/A self-control
# (JITLLM_VS_AA=1) run first on this harness, and the same IQR gate. Differences:
#
#   * One card, named by PCI bus order, is given to BOTH arms; the arms never
#     run at once, so neither sees the other's host load. JITLLM_VS_NODE binds
#     both arms' CPUs and memory to one NUMA node, since both run routed
#     experts on the host.
#   * The two arms read the same TOKENS. The prompt is a text file under
#     JITLLM_VS_PROMPTS (p-<name>.txt) that jitllm tokenizes itself; the baseline
#     wrapper is given the same name and reads its own token-id file made from
#     the ids jitllm reports for that text, so the engines are not each fed the
#     output of their own tokenizer.
#   * A sample is one process: load, prefill of the whole prompt, then decode of
#     JITLLM_VS_N tokens. Prefill and decode come out of the same process.
#   * The baseline wrapper prints ONE line, "prefill <tok/s> decode <tok/s>", from
#     the baseline's own accounting; it is the only place that engine is named.
#     It runs the baseline with no speculation, as jitllm runs none, and fails a
#     sample in which a draft was accepted.
#   * JITLLM_VS_AA=1 puts jitllm in both arms. JITLLM_VS_B (another binary) or
#     JITLLM_ENV_B (other settings) makes the B arm a different jitllm: a
#     jitllm A/B under the same gates and interleave.
#
# The jitllm arm runs `jitllm run -devices $JITLLM_DEVICES $JITLLM_RUN_FLAGS`
# (cuda:0) with JITLLM_ENV's assignments in its environment.
#
# A prompt whose greedy text repeats one fact routes to experts a warmed cache
# does not hold (85% expert-cache hits against 94% on running prose, 48 misses a
# token against 20), so a short repetitive prompt measures cache misses and not
# the engine.
#
# A foreign tenant on the host's cores moves both arms, and the box is shared,
# so before every sample the harness waits up to JITLLM_VS_WAIT seconds for the
# card to empty and the busy share of the CPUs the arms run on (every CPU when
# unpinned), measured over one second, to fall to JITLLM_VS_BUSY percent; the
# share is recorded, and a pair whose samples started above it is dropped. A
# sample that fails is retried once; a round that still lacks one is dropped,
# and the row is refused when more than a quarter of its rounds drop.
set -euo pipefail

# Under scripts/cap fd 9 already holds this lock EXCLUSIVE: a second open of
# the file would wait on its own parent, so the lock is re-taken on fd 9.
if [ "${JITLLM_NO_LOCK:-0}" != "1" ] && command -v flock >/dev/null 2>&1; then
  lock="${TMPDIR:-/tmp}/jitllm-cap.lock"
  if [ "$(readlink -f /proc/$$/fd/9 2>/dev/null)" != "$(readlink -f "$lock" 2>/dev/null)" ]; then
    exec 9>>"$lock"
  fi
  flock -w "${JITLLM_LOCK_WAIT:-1800}" -x 9 || { echo ">> REFUSING: the box stayed busy" >&2; exit 75; }
fi

NAME="${1:?usage: vs-baseline.sh <prompt-name> [rounds]}"
ROUNDS="${2:-10}"
JLM="${JITLLM_PATH:?JITLLM_PATH names the jlm container}"
BIN="${JITLLM_BIN:?JITLLM_BIN names the jitllm binary}"
PROMPTS="${JITLLM_VS_PROMPTS:?JITLLM_VS_PROMPTS names the directory holding p-<name>.txt}"
GPU="${JITLLM_VS_GPU:?JITLLM_VS_GPU names the card, in PCI bus order}"
N="${JITLLM_VS_N:-64}"
BUSY_MAX="${JITLLM_VS_BUSY:-20}"
WAIT="${JITLLM_VS_WAIT:-600}"
SOAK="${JITLLM_SOAK:-1}"
JDEV="${JITLLM_DEVICES:-cuda:0}"
JENV="${JITLLM_ENV:-}"
LOGDIR="${JITLLM_VS_LOGDIR:-$(mktemp -d)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PROMPT="$PROMPTS/p-$NAME.txt"
[ -r "$PROMPT" ] || { echo "no prompt $PROMPT" >&2; exit 1; }
mkdir -p "$LOGDIR"

if [ -z "${JITLLM_VS_AA:-}" ]; then
  BASELINE_CMD="${JITLLM_VS_BASELINE:?JITLLM_VS_BASELINE names the baseline wrapper (or set JITLLM_VS_AA=1)}"
  [ -x "$BASELINE_CMD" ] || { echo "$BASELINE_CMD is not an executable" >&2; exit 1; }
  NAME_B=baseline
else
  BIN_B="${JITLLM_VS_B:-$BIN}"
  JENV_B="${JITLLM_ENV_B:-$JENV}"
  NAME_B="jitllm${JITLLM_VS_B:+ $(basename "$BIN_B")}${JITLLM_ENV_B:+ ($JENV_B)}"
fi

PIN=()
if [ -n "${JITLLM_VS_NODE:-}" ]; then
  PIN=(numactl --cpunodebind="$JITLLM_VS_NODE" --membind="$JITLLM_VS_NODE")
  CPUS="$(cat "/sys/devices/system/node/node$JITLLM_VS_NODE/cpulist")"
else
  CPUS=$(seq -s, 0 $(( $(nproc --all) - 1 )))
fi

psi() { awk '/^some/{for(i=1;i<=NF;i++) if($i ~ /^avg10=/){sub("avg10=","",$i); print $i}}' /proc/pressure/cpu 2>/dev/null || echo 0; }
# A probe that cannot read the CPUs reads as fully busy, never as idle.
busy_now() { "$HERE/corebusy.py" "$CPUS" 2>/dev/null || echo 100; }
"$HERE/corebusy.py" "$CPUS" >/dev/null 2>&1 || { echo "corebusy.py cannot read the CPUs $CPUS" >&2; exit 1; }
gpu_idle() {
  local used
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 | tr -d ' ' || echo 0)
  [ "${used:-0}" -lt 1024 ]
}
gpu_clock() { nvidia-smi -i "${GPU%%,*}" --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo "?"; }

jitllm_with() {
  local log="$1" bin="$2" envs="$3"
  # shellcheck disable=SC2086 # JITLLM_ENV and JITLLM_RUN_FLAGS are word lists
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" $envs "${PIN[@]}" \
    "$bin" run -devices "$JDEV" ${JITLLM_RUN_FLAGS:-} -n "$N" "$JLM" <"$PROMPT" 2>"$log" >/dev/null || return 1
  sed -n 's|^prompt [0-9]* tok in [^(]*(\([0-9.]*\) tok/s)   decode [0-9]* tok in [^(]*(\([0-9.]*\) tok/s).*|\1 \2|p' "$log"
}
jitllm_arm() { jitllm_with "$1" "$BIN" "$JENV"; }
baseline_arm() {
  CUDA_DEVICE_ORDER=PCI_BUS_ID "${PIN[@]}" "$BASELINE_CMD" "$GPU" "$NAME" "$N" 2>"$1" | sed -n 's|^prefill \([0-9.]*\) decode \([0-9.]*\)$|\1 \2|p'
}
if [ -n "${JITLLM_VS_AA:-}" ]; then baseline_arm() { jitllm_with "$1" "$BIN_B" "$JENV_B"; }; fi

# quiet waits for the card to empty and the CPUs to fall to BUSY_MAX, up to
# WAIT seconds, and prints the busy share it settled at.
quiet() {
  local waited=0 b
  while :; do
    b=$(busy_now)
    if gpu_idle && awk -v b="$b" -v m="$BUSY_MAX" 'BEGIN{exit !(b <= m)}'; then break; fi
    [ "$waited" -ge "$WAIT" ] && break
    sleep 10
    waited=$((waited + 10))
  done
  gpu_idle || { echo "card $GPU stayed busy; stopping" >&2; exit 75; }
  echo "$b"
}

# sample prints "<prefill tok/s> <decode tok/s> <busy%> <sm clock,temp>", or
# nothing when the arm gave no rate twice. It fails, which stops the row, when
# the card stayed busy.
sample() {
  local arm="$1" b rates seq try
  for try in 1 2; do
    seq=$(date +%s%N)
    b=$(quiet) || return 75
    rates=$("${arm}_arm" "$LOGDIR/$seq-$arm.log") || true
    if [ -n "$rates" ]; then
      echo "$rates $b $(gpu_clock)"
      return
    fi
    echo "  $arm produced no sample (try $try; see $LOGDIR/$seq-$arm.log)" >&2
  done
}

echo "== $NAME  card $GPU${JITLLM_VS_NODE:+  node $JITLLM_VS_NODE}  n=$N  rounds=$ROUNDS  jitllm $(basename "$BIN") ($JENV) vs $NAME_B  logs $LOGDIR"
nvidia-smi -i "$GPU" --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true
echo "  soaking: $SOAK untimed run(s) of each arm"
for _ in $(seq 1 "$SOAK"); do sample jitllm >/dev/null; sample baseline >/dev/null; done

SAMPLES=""
dropped=0
for r in $(seq 1 "$ROUNDS"); do
  p=$(psi)
  if awk -v p="$p" 'BEGIN{exit !(p > 25)}'; then
    echo "round $r: CPU pressure is ${p}% over the last 10s, want < 25: refusing" >&2
    exit 75
  fi
  a1=$(sample jitllm); b1=$(sample baseline); b2=$(sample baseline); a2=$(sample jitllm)
  if [ -z "$a1" ] || [ -z "$b1" ] || [ -z "$b2" ] || [ -z "$a2" ]; then
    dropped=$((dropped + 1))
    echo "  round $r: dropped, a sample gave no rate after a retry; $dropped dropped so far" >&2
    if [ $((dropped * 4)) -gt "$ROUNDS" ]; then
      echo "more than a quarter of $ROUNDS rounds dropped: refusing the row" >&2
      exit 1
    fi
    continue
  fi
  printf "  round %d: jitllm %s | %s   %s %s | %s   (pp tg busy%% sm,temp)  psi %s\n" "$r" "$a1" "$a2" "$NAME_B" "$b1" "$b2" "$p"
  SAMPLES="$SAMPLES${a1% *} ${b1% *}
${a2% *} ${b2% *}
"
done
echo "  $dropped of $ROUNDS round(s) dropped"

echo "$SAMPLES" | BUSY_MAX="$BUSY_MAX" python3 -c '
import os, statistics, sys

busy_max = float(os.environ["BUSY_MAX"])
rows = []
for ln in sys.stdin:
    f = ln.split()
    if len(f) == 6:
        rows.append(tuple(float(x) for x in f))
dropped = 0
keep = []
for r in rows:
    if max(r[2], r[5]) > busy_max:
        dropped += 1
    else:
        keep.append(r)
if not keep:
    print("  every pair started on a busy host"); sys.exit(1)

def report(label, ia, ib):
    a = [r[ia] for r in keep]
    b = [r[ib] for r in keep]
    if min(a + b) <= 0:
        print("  %s: a zero sample" % label); return
    rs = sorted(x / y for x, y in zip(a, b))
    med = statistics.median(rs)
    iqr = rs[len(rs) * 3 // 4] - rs[len(rs) // 4]
    gate = "" if iqr / med <= 0.10 else "   REJECTED: IQR/median %.3f > 0.10" % (iqr / med)
    if len(rs) < 20:
        gate += "   (n=%d, below the 20 pairs the rule asks for)" % len(rs)
    print("  %-8s ratio %.4f  (IQR/median %.3f, n=%d)   jitllm %.2f  other arm %.2f tok/s (medians)%s"
          % (label, med, iqr / med, len(rs), statistics.median(a), statistics.median(b), gate))

report("prefill", 0, 3)
report("decode", 1, 4)
busy = [max(r[2], r[5]) for r in rows]
print("  host busy before a sample: median %.1f%%, max %.1f%%; %d pair(s) dropped above %.0f%%"
      % (statistics.median(busy), max(busy), dropped, busy_max))
'
