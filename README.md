# SplitSentry

**Find text dataset leakage before training your model.**

SplitSentry is a lightweight, local quality checker for text classification and other text-based machine learning datasets. It helps identify overlapping training, validation and test examples before they inflate model evaluation metrics.

This is an early-stage project (v0.1.0). Feedback, bug reports and reproducible examples are welcome.

## What it checks

- Exact duplicates using Unicode normalization, case folding and whitespace normalization.
- Exact text overlap across dataset splits.
- Conflicting labels attached to the same normalized text.
- Potential cross-split near duplicates using token-set Jaccard similarity.
- Empty text and missing labels.

Reports include counts, source row references and similarity scores, not raw example text or labels. All analysis runs locally; no API keys, network requests or third-party runtime dependencies are needed.

## Quick start

Requires Python 3.10 or newer. From the repository directory:

```bash
python -m splitsentry --split train=examples/train.csv --split test=examples/test.jsonl
```

Optional installation:

```bash
python -m pip install .
splitsentry --help
```

Input files may be UTF-8 CSV or JSON Lines, with a text field and an optional label field. Supply custom field names if necessary:

```bash
python -m splitsentry --split train=train.csv --split validation=valid.csv --split test=test.jsonl --text-field sentence --label-field category --output report.json
```

For CI, add `--fail-on-leakage` to exit with code 1 if cross-split exact or near duplicates are found. Invalid inputs exit with code 2. An incomplete near-duplicate scan prints a warning and is marked in the JSON report; a zero exit code is not proof that no leakage exists.

## Example

The small synthetic examples in this repository deliberately contain:
- One exact cross-split duplicate with conflicting labels.
- One near duplicate with a Jaccard score of about 0.86.
- One blank test example with a missing label.

CSV row references are record numbers beginning at 2 (header = 1), not necessarily physical line numbers when records span multiple lines. JSONL references are physical line numbers.

## Limitations

Near-duplicate checking uses unordered unique words. It can miss paraphrases and can flag texts with different meanings but similar words. Inspect flagged examples manually. The default comparison budget is 100,000 unique-text pairs; scanning is deterministic and can be incomplete. Raise the budget with `--max-comparisons` for manageable datasets. Exact checks always run over all loaded records. Larger inputs may require more memory; this version is not designed for large distributed datasets. It detects text overlap, not every form of data leakage.

## Development

Run tests without installing anything:

```bash
python -m unittest discover -s tests -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for ways to help. See [ROADMAP.md](ROADMAP.md) for planned milestones.

MIT licensed. No adoption, performance or external contributor claims are made for this initial release.
