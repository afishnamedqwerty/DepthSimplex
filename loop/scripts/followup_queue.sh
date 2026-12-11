#!/usr/bin/env bash
# Resumable queue for the post-review follow-ups. Each stage writes logs/queue/<stage>.done; rerunning skips
# finished stages, and every underlying script resumes from its own checkpoints/caches.
#   bash scripts/followup_queue.sh
#
# Host stability: the machine reset three times (2026-11-03, 11-04 x2) with no OOM/Xid in the kernel log, each time
# while the 14-thread CPU unimodality re-score ran concurrently with GPU work; long solo GPU runs never reset it.
# Stages therefore run strictly one at a time and CPU-heavy stages are thread-capped.
#
# Step 1b ANALYSIS is excluded at the user's instruction (the Step 1b models stay trained in runs/step1b/anchor);
# the Step 1 stop rule is therefore not lifted by this queue.
#
# Unimodality v4 re-score is limited to the models the registered v4 statistics use (Q1 rule: d_mlp = 256 column;
# dropout arm: d_model 8/64 at d_mlp = 256). The remaining unscored models feed only a reported-not-judged grid table.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/queue
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNI_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
AO_ROOT="$PWD/external/activation_oracles"   # persistent clone (pinned commit), /tmp does not survive reboots
UNI_CELLS=dm64_dmlp256,dm24_dmlp256,dm12_dmlp256,dm8_dmlp256,dm6_dmlp256,dm4_dmlp256,dm8_dmlp256_drop0.1,dm64_dmlp256_drop0.1

run() {  # run <stage> <log> <cmd...>
  local st=$1 lg=$2; shift 2
  [ -e "logs/queue/$st.done" ] && { echo "skip $st"; return 0; }
  echo "$(date +%T) start $st"
  if "$@" >> "logs/$lg.log" 2>&1; then touch "logs/queue/$st.done"; echo "$(date +%T) done $st"
  else echo "$(date +%T) FAILED $st (see logs/$lg.log)"; exit 1; fi
}

uv run python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable"; exit 1; }
[ -d "$AO_ROOT" ] || { echo "missing $AO_ROOT"; exit 1; }

# A: unimodality v4 re-score of the decision-relevant models (CPU only, GPU idle)
run uni_v4_planted uni_v4 uv run python scripts/step3_unimodality_v2.py --phase planted
run uni_v4_score uni_v4 uv run python scripts/step3_unimodality_v2.py --phase score --only "$UNI_CELLS"
run uni_v4_report uni_v4 uv run python scripts/step3_unimodality_v2.py --phase report
# B: Step 5 follow-up (GPU alone; needs >= 21 GB free)
run step5_followup step5_followup uv run python scripts/step5_followup.py --phase all --ao-root "$AO_ROOT"
# C: plateau retraining of the d_mlp = 256 column + Step 4 cells (GPU alone; 3 loader workers). dm64_dmlp256 is
# recomputed from step 0 (its 30k checkpoints reproduce the originals bit-for-bit, 5/5 seeds); the other cells
# warm-start from the original 30k weights (deviation logged) instead of recomputing identical steps 1..30000.
run plateau_train train_plateau uv run python scripts/train.py q1 --group step3_plateau \
  --set train.max_steps=60000 train.workers=3 +train.warm_start_group=step3 +train.warm_start_moment_steps=1000 \
  --only dm64_dmlp256,dm24_dmlp256,dm12_dmlp256,dm8_dmlp256,dm6_dmlp256,dm4_dmlp256,dm64_dmlp32,dm8_dmlp32
run plateau_analysis plateau_analysis uv run python scripts/step3_plateau.py --phase all
run followup_report followup_report uv run python scripts/followup_report.py
run memo memo uv run python scripts/decision_memo.py
echo "$(date +%T) queue finished"
