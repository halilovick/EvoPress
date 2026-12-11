#!/usr/bin/env python3
"""Add full-space runs to ``thesis_results/fullspace_ledger.csv``.

Torch-free. Every ledger row is read from a run's ``run_summary.json``; nothing is
typed by hand. ``--check`` rebuilds the existing ``fullspace_extension`` rows from
their run summaries and fails if any field differs, which shows that the rows added
here are extracted the same way as the existing ones.

Usage:
  python scripts/update_fullspace_ledger.py --check
  python scripts/update_fullspace_ledger.py --write
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "thesis_results/fullspace_ledger.csv"
RAW = REPO / "thesis_results/datalab_raw"
EXT = "datalab_raw/fullspace_extensions"

# Runs completed after the ledger was last updated (October/November 2026).
NEW_RUNS = [
    ("depthwarm_g150", f"{EXT}/fullspace_depthwarm_g150_seed2_attempt1"),
    *[("joint_s025_activeonly_g150", f"{EXT}/fullspace_joint_s025_activeonly_g150_seed{s}_attempt1") for s in range(3)],
    *[("joint_s025_layerbundle_pop4_g150", f"{EXT}/fullspace_joint_s025_layerbundle_pop4_g150_seed{s}_attempt1") for s in range(2)],
    # Structure-first sequential search: screening-protocol depth-only mask, frozen, G150 bit search.
    *[("seq_depthfrozen_g150", f"{EXT}/fullspace_depthfrozen_g150_seed{s}") for s in range(3)],
    # Effort-matched two-stage pipeline: 16-bit depth-only search (protocol F, G50), then frozen bits (G100).
    *[("matchedseq_depth_only_g50", f"{EXT}/fullspace_matchedseq_d50_q100/depth_only_f_s025_g50_seed{s}") for s in range(3)],
    *[("matchedseq_frozen_q100", f"{EXT}/fullspace_matchedseq_d50_q100/frozen_q100_seed{s}") for s in range(3)],
]


def blank(value) -> str:
    return "" if value is None else str(value)


def row_from_summary(condition: str, family: str, source: str) -> dict[str, str]:
    summary = json.loads((REPO / "thesis_results" / source / "run_summary.json").read_text(encoding="utf-8"))
    m = summary["final_metrics"]
    sc = summary.get("search_config", {})
    crossover = summary.get("crossover_type", "") if summary.get("crossover_enabled") else ""
    return {
        "condition": condition,
        "family": family,
        "seed": blank(sc.get("seed")),
        "generations": blank(sc.get("generations")),
        "population": blank(summary.get("population_size")),
        "crossover": crossover,
        "wikitext2_ppl": blank(m.get("wikitext2_ppl")),
        "c4_ppl": blank(m.get("c4_ppl")),
        "final_calibration_kl": blank(m.get("final_calibration_kl")),
        "best_search_fitness": blank(m.get("best_search_fitness")),
        "cost_bits": blank(m.get("compression_cost_bits")),
        "budget_difference_bits": blank(m.get("compression_difference_bits")),
        "active_avg_bits": blank(m.get("average_bitwidth_active")),
        "candidate_evaluations": blank(sc.get("candidate_evaluations_search_total")),
        "search_tokens": blank(sc.get("evaluation_tokens_search_total")),
        "runtime_seconds": blank(m.get("runtime_seconds")),
        "git_commit": blank(summary.get("git_commit")),
        "source": source,
    }


def read_ledger() -> tuple[list[str], list[dict[str, str]]]:
    with LEDGER.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def check(rows: list[dict[str, str]]) -> int:
    bad = 0
    for row in rows:
        if row["family"] != "fullspace_extension":
            continue
        rebuilt = row_from_summary(row["condition"], row["family"], row["source"])
        for key, value in row.items():
            if rebuilt[key] != value:
                bad += 1
                print(f"MISMATCH {row['condition']} seed {row['seed']}: {key} ledger={value!r} rebuilt={rebuilt[key]!r}")
    n = sum(r["family"] == "fullspace_extension" for r in rows)
    print(f"checked {n} existing fullspace_extension rows: {'all fields identical' if not bad else f'{bad} mismatches'}")
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="rebuild existing rows and compare")
    parser.add_argument("--write", action="store_true", help="append the new runs that are not yet in the ledger")
    args = parser.parse_args(argv)
    fields, rows = read_ledger()
    if args.check and check(rows):
        return 1
    present = {r["source"] for r in rows}
    new = [row_from_summary(cond, "fullspace_extension", src) for cond, src in NEW_RUNS if src not in present]
    for r in new:
        print(f"{'add' if args.write else 'would add'}: {r['condition']} seed {r['seed']}  W2 {r['wikitext2_ppl']}  "
              f"C4 {r['c4_ppl']}  KL {r['final_calibration_kl']}  cost {r['cost_bits']}")
    if args.write and new:
        with LEDGER.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writerows(new)
        print(f"appended {len(new)} rows to {LEDGER.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
