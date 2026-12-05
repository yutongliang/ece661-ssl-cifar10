#!/usr/bin/env python3
"""Build a CSV summary from the finalized low-label result JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "data_scarcity"
DEFAULT_OUTPUT = ROOT / "results" / "data_scarcity_summary.csv"


def row_for(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    label_match = re.search(r"_p(1|3|5|10)_", path.stem)
    if label_match is None:
        raise ValueError(f"Cannot determine label fraction from {path.name}")

    if path.stem.startswith("supervised_scratch_"):
        batch_match = re.search(r"_b(256|1024)_", path.stem)
        if batch_match is None:
            raise ValueError(f"Cannot determine supervised batch from {path.name}")
        method = "supervised"
        pretraining_batch = ""
        downstream_batch = batch_match.group(1)
    else:
        ssl_match = re.match(r"ssl_finetune_(simclr|simsiam)_pretrain_b(256|1024)_", path.stem)
        if ssl_match is None:
            raise ValueError(f"Cannot determine SSL method or batch from {path.name}")
        method = ssl_match.group(1)
        pretraining_batch = ssl_match.group(2)
        downstream_batch = str(payload["batch_size"])

    return {
        "method": method,
        "pretraining_batch": pretraining_batch,
        "downstream_batch": downstream_batch,
        "label_percent": label_match.group(1),
        "num_labeled_examples": str(payload["num_labeled_examples"]),
        "test_top1_percent": f"{100 * payload['test_top1_accuracy']:.2f}",
        "result_file": path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = [row_for(path) for path in sorted(args.results_dir.glob("*.json"))]
    if len(rows) != 23:
        raise ValueError(f"Expected 23 finalized result files; found {len(rows)}")
    rows.sort(key=lambda row: (int(row["label_percent"]), row["method"], row["pretraining_batch"]))

    fields = list(rows[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
