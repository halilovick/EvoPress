#!/usr/bin/env python3
"""Plan the zero-shot downstream evaluation of the full-space final models.

This script needs no GPU, model weights or PyTorch. It writes a job list in the
format of ``scripts/plan_exact_replays.py`` for ``evo_exact_lmeval.py``:

* ``dense``: the 16-bit model (E0);
* ``own_uniform3``: uniform 3-bit quantization (E1);
* ``own_E2s{0,1,2}``, ``own_J12s{0,1,2}``, ``own_E3s{0,1,2}``: the completed
  final candidates of quantization-only search and of joint search at
  s = 0.125 and s = 0.25, exactly as stored (no repair).

Every quantized job is checked statically against the group-wise exact budget;
a job that would need repair is rejected. Nothing is evaluated here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from plan_exact_replays import FULLSPACE_CANDIDATES, job  # noqa: E402
from src.exact_replay import (  # noqa: E402
    build_replay_bits,
    level_deficits,
    load_final_candidate,
    mistral_module_sizes,
    size_groups,
)

DEFAULT_SOURCES = ("E2s0", "E2s1", "E2s2", "J12s0", "J12s1", "J12s2", "E3s0", "E3s1", "E3s2")
EXTRA_SOURCES = ("IAs0", "IAs1", "IAs2", "DWs0", "P4s0", "P4s1", "LXs0")


def build_plan(root: Path, labels: list[str]) -> dict[str, Any]:
    groups = size_groups(mistral_module_sizes())
    sources: dict[str, dict[str, Any]] = {}
    for label in labels:
        rel = FULLSPACE_CANDIDATES[label]
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing candidate {label}: {path}")
        cand = load_final_candidate(path)
        cand["source"] = rel
        sources[label] = cand

    jobs = [
        job("dense", "L", "RQ1 reference", "dense 16-bit model (E0)", {"rule": "none"}, precision="fp16"),
        job("own_uniform3", "L", "RQ1", "uniform 3-bit quantization (E1)", {"rule": "none"},
            {"rule": "uniform", "bitwidth": 3}, {"scope": "none", "seed": 0}),
    ]
    for label in labels:
        jobs.append(job(f"own_{label}", "L", "RQ1", "completed final candidate, as stored",
                        {"source": label}, {"source": label, "fill": "donor"}, {"scope": "none", "seed": 0}))

    for entry in jobs:
        if entry["precision"] != "quantized":
            continue
        mask = entry["mask"]
        drop = sources[mask["source"]]["drop"] if "source" in mask else {"attn": [False] * 32, "mlp": [False] * 32}
        bits, _ = build_replay_bits(entry, drop, sources, groups)
        deficits = level_deficits(groups, bits, drop)
        if any(deficits):
            raise ValueError(f"Job {entry['id']} violates the exact budget (deficits {deficits}).")
        entry["static_deficits"] = deficits
        entry["removed"] = [sum(drop["attn"]), sum(drop["mlp"])]

    return {
        "version": 1,
        "purpose": "zero-shot LM-eval of full-space final models",
        "reference_bitwidth": 3,
        "levels": [2, 3, 4, 5, 6],
        "sources": {label: cand["source"] for label, cand in sources.items()},
        "jobs": jobs,
    }


SEQ = "thesis_results/datalab_raw/fullspace_extensions"
SEQUENTIAL_CANDIDATES = {
    # Structure-first sequential search, mask from the screening depth-only search.
    **{f"SFs{s}": f"{SEQ}/fullspace_depthfrozen_g150_seed{s}/final_candidate.json" for s in range(3)},
    # Effort-matched two-stage search: protocol-F depth-only G50, then frozen bits G100.
    **{f"MSs{s}": f"{SEQ}/fullspace_matchedseq_d50_q100/frozen_q100_seed{s}/final_candidate.json" for s in range(3)},
}


def build_sequential_plan(root: Path) -> dict[str, Any]:
    """The six sequential (frozen-mask) final models, exactly as stored.

    Same job form as the ``own_*`` jobs of the default plan; the dense and
    uniform references were already evaluated and are not repeated.
    """
    groups = size_groups(mistral_module_sizes())
    sources: dict[str, dict[str, Any]] = {}
    jobs = []
    for label, rel in SEQUENTIAL_CANDIDATES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing candidate {label}: {path}")
        cand = load_final_candidate(path)
        cand["source"] = rel
        sources[label] = cand
        entry = job(f"own_{label}", "L", "RQ1", "sequential final candidate, as stored",
                    {"source": label}, {"source": label, "fill": "donor"}, {"scope": "none", "seed": 0})
        bits, _ = build_replay_bits(entry, cand["drop"], sources, groups)
        deficits = level_deficits(groups, bits, cand["drop"])
        if any(deficits):
            raise ValueError(f"Job {entry['id']} violates the exact budget (deficits {deficits}).")
        entry["static_deficits"] = deficits
        entry["removed"] = [sum(cand["drop"]["attn"]), sum(cand["drop"]["mlp"])]
        jobs.append(entry)
    return {
        "version": 1,
        "purpose": "zero-shot LM-eval of the sequential (frozen-mask) final models",
        "reference_bitwidth": 3,
        "levels": [2, 3, 4, 5, 6],
        "sources": {label: cand["source"] for label, cand in sources.items()},
        "jobs": jobs,
    }


REPLAY_PLAN_125 = "thesis_results/exact_replay_plan_125/replay_plan.json"
INDEPENDENT_JOBS = [f"ind_DO12s{i}_QE2s{i}_shift" for i in range(3)] + [f"ind_DO25s{i}_QE2s{i}_shift" for i in range(3)]


def build_independent_plan(root: Path) -> dict[str, Any]:
    """The six independent compositions, copied verbatim from the replay plan.

    The jobs keep their replay ids, masks, bit-width rules and repair settings, so
    the evaluated candidates are those of the replay batches; the runner records
    their bit-width hashes, which are compared with the replay results.
    """
    replay_plan = json.loads((root / REPLAY_PLAN_125).read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in replay_plan["jobs"]}
    jobs = []
    for job_id in INDEPENDENT_JOBS:
        entry = json.loads(json.dumps(by_id[job_id]))
        entry["tier"] = "L"
        jobs.append(entry)
    labels = sorted({entry["mask"]["source"] for entry in jobs} | {entry["bits"]["source"] for entry in jobs})
    groups = size_groups(mistral_module_sizes())
    sources = {}
    for label in labels:
        cand = load_final_candidate(root / replay_plan["sources"][label])
        sources[label] = cand
    for entry in jobs:
        drop = sources[entry["mask"]["source"]]["drop"]
        entry["removed"] = [sum(drop["attn"]), sum(drop["mlp"])]
        bits, _ = build_replay_bits(entry, drop, sources, groups)
        entry["static_deficits"] = level_deficits(groups, bits, drop)
    return {
        "version": 1,
        "purpose": "zero-shot LM-eval of the independent compositions (replay candidates)",
        "reference_bitwidth": 3,
        "levels": [2, 3, 4, 5, 6],
        "replay_plan": REPLAY_PLAN_125,
        "sources": {label: replay_plan["sources"][label] for label in labels},
        "jobs": jobs,
    }


HEURISTIC_JOBS = ["h25_late_layer_nu", "h25_late_layer_keep_last_nu", "h25_random_s0_nu",
                  "h25_random_s1_nu", "h25_random_s2_nu", "h25_bi_score_nu"]
BI_SCORES_FILE = "results/exact_replays/replay_20261008/block_influence_scores.json"


def build_heuristic_plan(root: Path) -> dict[str, Any]:
    """The six 25% removal-rule / random-mask models with near-uniform precision.

    Jobs are copied verbatim from the replay plan (same masks, bit-width rule, no
    repair). The block-influence mask is built from the scores recorded by the
    replay run (``BI_SCORES_FILE``); pass the same file as ``--bi_scores_file``.
    """
    from src.exact_replay import heuristic_mask, score_mask

    replay_plan = json.loads((root / REPLAY_PLAN_125).read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in replay_plan["jobs"]}
    scores = json.loads((root / BI_SCORES_FILE).read_text(encoding="utf-8"))["scores"]
    groups = size_groups(mistral_module_sizes())
    jobs = []
    for job_id in HEURISTIC_JOBS:
        entry = json.loads(json.dumps(by_id[job_id]))
        entry["tier"] = "L"
        spec = entry["mask"]
        if spec["rule"] == "bi_score":
            drop = score_mask(scores, int(spec["k_attn"]), int(spec["k_mlp"]))
        else:
            drop = heuristic_mask(spec["rule"], 32, int(spec["k_attn"]), int(spec["k_mlp"]), int(spec.get("seed", 0)))
        entry["removed"] = [sum(drop["attn"]), sum(drop["mlp"])]
        bits, _ = build_replay_bits(entry, drop, {}, groups)
        entry["static_deficits"] = level_deficits(groups, bits, drop)
        if any(entry["static_deficits"]):
            raise ValueError(f"{job_id} would need repair: {entry['static_deficits']}")
        jobs.append(entry)
    return {
        "version": 1,
        "purpose": "zero-shot LM-eval of the 25% removal-rule and random-mask models (near-uniform precision)",
        "reference_bitwidth": 3,
        "levels": [2, 3, 4, 5, 6],
        "replay_plan": REPLAY_PLAN_125,
        "bi_scores_file": BI_SCORES_FILE,
        "sources": {},
        "jobs": jobs,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo_root", default=str(REPO_ROOT))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--include_variants", action="store_true",
                        help="Also add the RQ2 variants (IA, DW, P4, LX); not part of the default 11 models.")
    parser.add_argument("--set", default="fullspace", choices=["fullspace", "independent", "sequential", "heuristic"],
                        help="independent: the six independent compositions of the replay batches; "
                             "sequential: the six frozen-mask sequential finals.")
    args = parser.parse_args(argv)
    if args.set == "independent":
        plan = build_independent_plan(Path(args.repo_root))
    elif args.set == "heuristic":
        plan = build_heuristic_plan(Path(args.repo_root))
    elif args.set == "sequential":
        plan = build_sequential_plan(Path(args.repo_root))
    else:
        labels = list(DEFAULT_SOURCES) + (list(EXTRA_SOURCES) if args.include_variants else [])
        plan = build_plan(Path(args.repo_root), labels)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lmeval_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Zero-shot LM-eval plan ({plan['purpose']})", "", f"Jobs: {len(plan['jobs'])}", "",
             "| Job | Precision | Removed (attn, MLP) | Repair | Mask source |", "| --- | --- | --- | --- | --- |"]
    for entry in plan["jobs"]:
        source = plan["sources"].get(entry["mask"].get("source", ""), "-")
        repair = (entry.get("repair") or {}).get("scope", "-")
        lines.append(f"| `{entry['id']}` | {entry['precision']} | {entry.get('removed', [0, 0])} | {repair} | {source} |")
    (out / "lmeval_plan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"jobs={len(plan['jobs'])} written to {out / 'lmeval_plan.json'}")


if __name__ == "__main__":
    main()
