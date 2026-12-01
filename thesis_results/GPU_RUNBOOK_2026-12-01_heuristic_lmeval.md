# DataLab runbook: zero-shot LM-eval of the six 25% removal-rule / random-mask models

Prepared 2026-12-01. Evaluation only; about 30-45 minutes on the A40 (6 models, ~5 min each).
- Output goes to the new directory `results/exact_lmeval/heuristic_lmeval/`. Nothing completed is modified.
- Settings are the same as the 11-model LM-eval (ARC-Easy acc_norm, PIQA acc_norm, WinoGrande acc, 0-shot).
- The block-influence mask is built from the scores recorded in `results/exact_replays/replay_20261008/block_influence_scores.json`
  (same file as the replay), so no calibration data is needed.

## 0. Setup

```bash
source ~/venvs/evopress-sep2026/bin/activate
export PYTHONNOUSERSITE=1
source ~/replay_env.sh
cd ~/evopress-crossover-v3
git fetch origin && git checkout agent/evopress-crossover-v3 && git merge --ff-only origin/agent/evopress-crossover-v3
git log --oneline -1                                  # expect the commit named in the chat message
nvidia-smi --query-gpu=name,memory.used --format=csv   # expect A40, ~0 MiB used
```

## 1. Dry run (builds and budget-checks the six candidates, ~2 min)

```bash
python evo_exact_lmeval.py --plan thesis_results/exact_lmeval_plan_heuristic/lmeval_plan.json \
  --quant_db "$QUANT_DB" --output_dir /tmp/smoke_lmeval_heur_dryrun --dry_run \
  --bi_scores_file results/exact_replays/replay_20261008/block_influence_scores.json 2>&1 | grep -E "^\[|Jobs selected"
# expect 6 lines "[validated] ..."
```

## 2. Full run (detached; resumable: rerun the same command after an interruption)

```bash
mkdir -p results/exact_lmeval/heuristic_lmeval
nohup python evo_exact_lmeval.py --plan thesis_results/exact_lmeval_plan_heuristic/lmeval_plan.json \
  --quant_db "$QUANT_DB" --output_dir results/exact_lmeval/heuristic_lmeval \
  --bi_scores_file results/exact_replays/replay_20261008/block_influence_scores.json \
  > results/exact_lmeval/heuristic_lmeval/run.log 2>&1 &
echo "PID $!"
```

## 3. Progress

```bash
grep -E "^\[|Jobs selected" results/exact_lmeval/heuristic_lmeval/run.log
ls results/exact_lmeval/heuristic_lmeval/jobs/*/result.json 2>/dev/null | wc -l    # of 6
pgrep -af evo_exact_lmeval || echo "process finished"
```

## 4. Check against the replay records and commit

```bash
python - <<'PY'
import json, glob
for p in sorted(glob.glob("results/exact_lmeval/heuristic_lmeval/jobs/*/result.json")):
    r = json.load(open(p)); j = r["job"]["id"]
    ref = json.load(open(glob.glob(f"results/exact_replays/*/jobs/{j}/result.json")[0]))
    print(j, r["status"], "bits identical to replay:", r["details"]["bits_sha256"] == ref["details"]["bits_sha256"])
PY
pip list --format=freeze > results/exact_lmeval/heuristic_lmeval/environment_freeze.txt
git add thesis_results/exact_lmeval_plan_heuristic results/exact_lmeval/heuristic_lmeval
git commit -m "Zero-shot LM-eval of the six 25% removal-rule / random-mask models"
git pull --rebase origin agent/evopress-crossover-v3
git push origin agent/evopress-crossover-v3
git log --oneline -2
```
