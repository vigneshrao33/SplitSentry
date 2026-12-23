from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import audit, read_records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit CSV or JSONL text datasets for split leakage.")
    parser.add_argument("--split", action="append", required=True, metavar="NAME=FILE",
                        help="Repeat for each dataset split, e.g. train=train.csv")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--max-comparisons", type=int, default=100_000)
    parser.add_argument("--max-findings", type=int, default=100)
    parser.add_argument("--output", type=Path, help="Write a JSON report instead of stdout")
    parser.add_argument("--fail-on-leakage", action="store_true",
                        help="Exit 1 if exact or possible near-duplicate cross-split leakage is found")
    args = parser.parse_args(argv)
    try:
        records = []
        names = set()
        for spec in args.split:
            name, separator, filename = spec.partition("=")
            if not separator or not name.strip() or not filename or name in names:
                raise ValueError(f"invalid or duplicate split: {spec!r}")
            names.add(name)
            records.extend(read_records(Path(filename), name, args.text_field, args.label_field))
        if len(names) < 2:
            raise ValueError("provide at least two distinct splits")
        report = audit(records, threshold=args.threshold,
                       max_comparisons=args.max_comparisons, max_findings=args.max_findings)
        # Preserve empty split names in the report.
        for name in sorted(names):
            report["splits"].setdefault(name, {"rows": 0, "blank_text": 0, "missing_label": 0})
        result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            if any(args.output.resolve() == Path(s.partition("=")[2]).resolve() for s in args.split):
                raise ValueError("output cannot overwrite an input dataset")
            args.output.write_text(result, encoding="utf-8")
        else:
            print(result, end="")
        if not report["near_duplicate_scan"]["complete"]:
            print("Warning: near-duplicate scan incomplete; findings are not exhaustive.",
                  file=sys.stderr)
        if args.fail_on_leakage and (
            report["counts"]["cross_split_exact_groups"] or report["counts"]["near_duplicate_pairs"]
        ):
            return 1
        return 0
    except (OSError, ValueError, csv_error) as exc:
        parser.exit(2, f"Error: {exc}\n")


from csv import Error as csv_error

if __name__ == "__main__":
    sys.exit(main())
