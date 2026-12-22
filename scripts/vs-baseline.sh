#!/usr/bin/env bash
# Compare jitllm against a baseline engine on one card and one prompt, PAIRED
# and INTERLEAVED, and report the median of per-pair ratios with its IQR, for
# prefill and for decode.
#
#   JITLLM_BIN=./jitllm JITLLM_PATH=model.jlm JITLLM_VS_BASELINE=./baseline-run \
#     JITLLM_VS_PROMPTS=prompts JITLLM_VS_GPU=0 scripts/vs-baseline.sh d32k 10
#
# It is scripts/vs-llamacpp.sh's discipline carried to a baseline that cannot be
# driven in process: ABBA rounds, a process per sample, the A/A self-control
# (JITLLM_VS_AA=1) run first on this harness, and the same IQR gate. Differences:
#
#   * One card, named by PCI bus order, is given to BOTH arms; the arms never
#     run at once, so neither sees the other's host load.
#   * The two arms read the same TOKENS. The prompt is a text file under
#     JITLLM_VS_PROMPTS (p-<name>.txt) that jitllm tokenizes itself; the baseline
#     wrapper is given the same name and reads its own token-id file made from
#     the ids jitllm reports for that text, so the engines are not each fed the
#     output of their own tokenizer.
#   * A sample is one process: load, prefill of the whole prompt, then decode of
#     JITLLM_VS_N tokens. Prefill and decode come out of the same process.
#   * The baseline wrapper prints ONE line, "prefill <tok/s> decode <tok/s>", from
#     the baseline's own accounting; it is the only place that engine is named.
#
# A foreign tenant on the host's cores moves both arms (both compute experts
# on the host), and the box is shared, so every sample records the busy share of
# every CPU measured over one second just before it, and the summary reports it.
# A pair whose samples started above JITLLM_VS_BUSY percent busy is dropped.
set -euo pipefail

NAME="${1:?usage: vs-baseline.sh <prompt-name> [rounds]}"
ROUNDS="${2:-10}"
JLM="${JITLLM_PATH:?JITLLM_PATH names the jlm container}"
BIN="${JITLLM_BIN:?JITLLM_BIN names the jitllm binary}"
PROMPTS="${JITLLM_VS_PROMPTS:?JITLLM_VS_PROMPTS names the directory holding p-<name>.txt}"
GPU="${JITLLM_VS_GPU:?JITLLM_VS_GPU names the card, in PCI bus order}"
N="${JITLLM_VS_N:-64}"
BUSY_MAX="${JITLLM_VS_BUSY:-20}"
SOAK="${JITLLM_SOAK:-1}"
LOGDIR="${JITLLM_VS_LOGDIR:-$(mktemp -d)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PROMPT="$PROMPTS/p-$NAME.txt"
[ -r "$PROMPT" ] || { echo "no prompt $PROMPT" >&2; exit 1; }
mkdir -p "$LOGDIR"

if [ -z "${JITLLM_VS_AA:-}" ]; then
  BASE="${JITLLM_VS_BASELINE:?JITLLM_VS_BASELINE names the baseline wrapper (or set JITLLM_VS_AA=1)}"
  [ -x "$BASE" ] || { echo "$BASE is not an executable" >&2; exit 1; }
fi

if [ -r /proc/pressure/cpu ]; then
  P=$(awk '/^some/{for(i=1;i<=NF;i++) if($i ~ /^avg10=/){sub("avg10=","",$i); print $i}}' /proc/pressure/cpu)
  if [ "$(echo "$P > 25" | bc)" = "1" ]; then
    echo "refusing: CPU pressure is ${P}% over the last 10s, want < 25" >&2
    exit 1
  fi
fi

ALLCPUS=$(seq -s, 0 $(( $(nproc --all) - 1 )))
busy_now() { "$HERE/corebusy.py" "$ALLCPUS" 2>/dev/null || echo 0; }
gpu_idle() {
  local used
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 0)
  [ "${used:-0}" -lt 1024 ]
}

jitllm_arm() {
  local log="$1"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" "$BIN" run -devices cuda:0 -n "$N" "$JLM" <"$PROMPT" 2>"$log" >/dev/null || return 1
  sed -n 's|^prompt [0-9]* tok in [^(]*(\([0-9.]*\) tok/s)   decode [0-9]* tok in [^(]*(\([0-9.]*\) tok/s).*|\1 \2|p' "$log"
}
baseline_arm() {
  local log="$1"
  "$BASE" "$GPU" "$NAME" "$N" 2>"$log" | sed -n 's|^prefill \([0-9.]*\) decode \([0-9.]*\)$|\1 \2|p'
}
if [ -n "${JITLLM_VS_AA:-}" ]; then baseline_arm() { jitllm_arm "$@"; }; fi

SEQ=0
sample() {
  local arm="$1" b rates
  SEQ=$((SEQ + 1))
  for _ in $(seq 1 60); do
    gpu_idle && break
    sleep 10
  done
  gpu_idle || { echo "card $GPU stayed busy; stopping" >&2; exit 75; }
  b=$(busy_now)
  rates=$("${arm}_arm" "$LOGDIR/$SEQ-$arm.log") || true
  [ -n "$rates" ] || { echo "$arm produced no sample (see $LOGDIR/$SEQ-$arm.log)" >&2; exit 1; }
  echo "$rates $b"
}

echo "== $NAME  card $GPU  n=$N  rounds=$ROUNDS  logs $LOGDIR"
echo "  soaking: $SOAK untimed run(s) of each arm"
for _ in $(seq 1 "$SOAK"); do sample jitllm >/dev/null; sample baseline >/dev/null; done

SAMPLES=""
for r in $(seq 1 "$ROUNDS"); do
  a1=$(sample jitllm); b1=$(sample baseline); b2=$(sample baseline); a2=$(sample jitllm)
  printf "  round %d: jitllm %s | %s   baseline %s | %s   (pp tg busy%%)\n" "$r" "$a1" "$a2" "$b1" "$b2"
  SAMPLES="$SAMPLES$a1 $b1
$a2 $b2
"
done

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
