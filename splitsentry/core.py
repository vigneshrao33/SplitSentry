"""Local auditing for labeled text datasets (Python standard library only)."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


@dataclass(frozen=True)
class Record:
    split: str
    row: int
    text: str
    label: str | None

    @property
    def location(self):
        return {"split": self.split, "row": self.row}


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_records(path: Path, split: str, text_field: str, label_field: str) -> list[Record]:
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig", newline="") as f:
        if suffix == ".csv":
            reader = csv.DictReader(f)
            if not reader.fieldnames or text_field not in reader.fieldnames:
                raise ValueError(f"{path}: missing text column {text_field!r}")
            rows = list(enumerate(reader, start=2))
        elif suffix == ".jsonl":
            rows = []
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                rows.append((line_number, item))
        else:
            raise ValueError(f"{path}: expected .csv or .jsonl")
    result = []
    for number, item in rows:
        if not isinstance(item, dict) or text_field not in item:
            raise ValueError(f"{path}: row {number} is missing {text_field!r}")
        raw_text = item[text_field]
        if raw_text is not None and not isinstance(raw_text, str):
            raise ValueError(f"{path}: row {number} text must be a string or null")
        raw_label = item.get(label_field)
        if raw_label is not None and not isinstance(raw_label, (str, int, float, bool)):
            raise ValueError(f"{path}: row {number} label must be a scalar")
        label = str(raw_label).strip() if raw_label is not None else None
        result.append(Record(split, number, raw_text or "", label or None))
    return result


def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text, flags=re.UNICODE))


def audit(records: list[Record], *, threshold: float = 0.8,
          max_comparisons: int = 100_000, max_findings: int = 100) -> dict:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if max_comparisons < 0 or max_findings < 0:
        raise ValueError("limits cannot be negative")
    grouped = defaultdict(list)
    splits = defaultdict(lambda: {"rows": 0, "blank_text": 0, "missing_label": 0})
    for record in records:
        stats = splits[record.split]
        stats["rows"] += 1
        value = normalize(record.text)
        if not value:
            stats["blank_text"] += 1
        else:
            grouped[value].append(record)
        if record.label is None:
            stats["missing_label"] += 1
    counts = {"duplicate_groups": 0, "cross_split_exact_groups": 0,
              "label_conflict_groups": 0, "near_duplicate_pairs": 0}
    findings: dict[str, list] = {key: [] for key in counts}

    def finding(kind, detail):
        counts[kind] += 1
        if len(findings[kind]) < max_findings:
            findings[kind].append(detail)

    for group in grouped.values():
        if len(group) < 2:
            continue
        detail = {"locations": [r.location for r in group[:20]],
                  "group_size": len(group), "locations_truncated": len(group) > 20}
        finding("duplicate_groups", detail)
        if len({r.split for r in group}) > 1:
            finding("cross_split_exact_groups", detail)
        if len({r.label for r in group if r.label is not None}) > 1:
            finding("label_conflict_groups", detail)

    # Compare unique normalized texts, not every row. Only cross-split pairs
    # qualify. Cap the full pair scan, including skipped same-split pairs.
    unique = [(tokens(value), group) for value, group in grouped.items()]
    comparisons = 0
    total_pairs = len(unique) * (len(unique) - 1) // 2
    for (left_tokens, left), (right_tokens, right) in combinations(unique, 2):
        if comparisons >= max_comparisons:
            break
        comparisons += 1
        left_splits = {r.split for r in left}
        right_splits = {r.split for r in right}
        if len(left_splits | right_splits) < 2:
            continue
        union = left_tokens | right_tokens
        if not union:
            continue
        score = len(left_tokens & right_tokens) / len(union)
        if score >= threshold:
            a, b = next((a, b) for a in left for b in right if a.split != b.split)
            finding("near_duplicate_pairs", {
                "left": a.location, "right": b.location,
                "similarity": round(score, 4)})
    return {"schema_version": 1, "splits": dict(splits), "counts": counts,
            "findings": findings, "near_duplicate_scan": {
                "threshold": threshold, "pairs_scanned": comparisons,
                "total_unique_text_pairs": total_pairs,
                "complete": comparisons == total_pairs},
            "finding_limit_per_category": max_findings}
