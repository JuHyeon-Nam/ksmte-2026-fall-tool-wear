"""Verify the archived six-path predictions with a separate, frozen feature bundle."""

import csv
import hashlib
import json
import os
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import scipy
from predict_current import ROOT, CurrentModel, load_features
from temporal import StageHistory

SPLIT_SIZES = {"FIT": 392, "CAL": 56, "TEST": 224}
EXPECTED_IDS = "58e1031a832e8cab639f73187819a11c9c2c4c152d403d4e1c8f2198b4d3ceb0"
EXPECTED_CM = {
    "current": [[17, 2, 0], [2, 98, 1], [0, 4, 35]],
    "sequential": [[18, 1, 0], [0, 101, 0], [0, 4, 35]],
}
TOLERANCE = 1e-11


def verify_bundle(root):
    """Reject a different input archive even if aggregate counts happen to match."""
    expected = json.loads((ROOT / "models/replay_checksums.json").read_text())
    for name, digest in expected.items():
        with (root / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Archived file checksum mismatch: {name}")


def check_splits(meta, indices):
    seen = set()
    for name, size in SPLIT_SIZES.items():
        ids = set(meta[name])
        if len(meta[name]) != size or len(ids) != size or ids & seen:
            raise ValueError(f"Invalid size, duplicate or overlapping IDs in {name}.")
        seen.update(ids)
    rows = {r["index"]: r for r in meta["rows"]}
    if indices is None or set(indices) != seen or len(indices) != len(seen):
        raise ValueError("Feature IDs differ from the archived split.")
    if set(rows) != seen or len(meta["rows"]) != len(seen):
        raise ValueError("Expected one metadata row per hole.")
    return rows


def check_reference_ids(refs, test):
    ids = [int(row["index"]) for row in refs]
    if len(ids) != 159 or len(set(ids)) != len(ids):
        raise ValueError("Expected 159 unique scoring IDs.")
    if not set(ids).issubset(test):
        raise ValueError("Scoring IDs must belong to TEST.")
    key = ",".join(str(i) for i in sorted(ids))
    if hashlib.sha256(key.encode("ascii")).hexdigest() != EXPECTED_IDS:
        raise ValueError("Scoring IDs differ from the archived evaluation set.")


def compare_probabilities(actual, expected, label):
    if actual.shape != expected.shape or not (
        np.isfinite(actual).all() and np.isfinite(expected).all()
    ):
        raise ValueError(f"Invalid shape or non-finite probabilities: {label}.")
    error = float(np.max(np.abs(actual - expected)))
    if error >= TOLERANCE:
        raise ValueError(f"{label} probability mismatch: {error:.4g}.")
    return error


def smooth_by_run(current, lookup, rows, test, retention):
    """Update on all 224 TEST observations, without reading any reference labels."""
    estimates = {}
    run_counts = Counter()
    for run in sorted({rows[i]["run"] for i in test}):
        history = StageHistory(retention)
        for i in sorted(i for i in test if rows[i]["run"] == run):
            estimates[i] = history.update(current[lookup[i]])
            run_counts[run] += 1
    return np.asarray([estimates[i] for i in test]), dict(run_counts)


def score(refs, rows, indices, current, test, sequential):
    check_reference_ids(refs, test)
    scored_ids = [int(r["index"]) for r in refs]
    labels = np.array([int(r["reference"]) for r in refs])
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Invalid reference stage.")

    results = [
        {
            "index": i,
            "tool": rows[i]["tool"],
            "hole": rows[i]["hole"],
            "reference": int(y),
            "direct_photo": r["direct_photo"],
        }
        for i, y, r in zip(scored_ids, labels, refs)
    ]
    summary = {}
    for name, ids, predictions in (
        ("current", indices, current),
        ("sequential", test, sequential),
    ):
        lookup = {int(i): j for j, i in enumerate(ids)}
        prob = predictions[[lookup[i] for i in scored_ids]]
        frozen = np.array([[float(r[f"{name}_p{k}"]) for k in range(3)] for r in refs])
        error = compare_probabilities(prob, frozen, name)
        predicted = prob.argmax(axis=1)
        expected = [int(r[f"{name}_prediction"]) for r in refs]
        summary[f"{name}_classes_match"] = bool(np.array_equal(predicted, expected))
        if not summary[f"{name}_classes_match"]:
            raise ValueError(f"{name} class predictions differ from the archive.")
        cm = np.zeros((3, 3), dtype=int)
        np.add.at(cm, (labels, predicted), 1)
        if cm.tolist() != EXPECTED_CM[name]:
            raise ValueError(f"{name} confusion matrix mismatch.")
        summary[f"{name}_correct"] = int(cm.trace())
        summary[f"{name}_accuracy"] = float(cm.trace() / len(refs))
        summary[f"{name}_CM"] = cm.tolist()
        summary[f"max_probability_error_original_{name}159"] = error
        for row, y, p in zip(results, predicted, prob):
            row[f"{name}_prediction"] = int(y)
            row.update({f"{name}_p{k}": float(v) for k, v in enumerate(p)})
    summary["all_original159_classes_match"] = (
        summary["current_classes_match"] and summary["sequential_classes_match"]
    )
    return results, summary


def breakdown(records):
    """Each dimension partitions the same scored holes, not additional trials."""
    report = {}
    for field in ("tool", "direct_photo", "reference"):
        groups = {}
        for key in sorted({row[field] for row in records}):
            group = [row for row in records if row[field] == key]
            a = [r["current_prediction"] == r["reference"] for r in group]
            b = [r["sequential_prediction"] == r["reference"] for r in group]
            groups[str(key)] = {
                "holes": len(group),
                "current_correct": sum(a),
                "sequential_correct": sum(b),
                "delta": sum(b) - sum(a),
            }
        report[field] = groups
    return report


def replay(root, out):
    verify_bundle(root)
    meta = json.loads((root / "data/split_and_runs.json").read_text())
    features, indices = load_features(root / "data/features672.npz")
    rows = check_splits(meta, indices)
    model = CurrentModel(root / "models")
    prediction = model.predict(features, include_head=True)
    current = prediction["probabilities"]
    with np.load(root / "reference/original_added_head672.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["indices"], indices):
            raise ValueError("Added-head feature ordering mismatch.")
        added_error = compare_probabilities(
            prediction["head_probabilities"], saved["probabilities"], "added head"
        )

    lookup = {int(i): j for j, i in enumerate(indices)}
    test = meta["TEST"]
    retention = float(model.parameters["retention"])
    sequential, counts = smooth_by_run(current, lookup, rows, test, retention)
    with (root / "reference/original159.csv").open(newline="") as stream:
        refs = list(csv.DictReader(stream))
    records, summary = score(refs, rows, indices, current, test, sequential)
    summary.update(
        new_fit_calls=0,
        raw_audio_reads=0,
        feature_parents=len(indices),
        TEST_inputs=len(test),
        scored_reference_holes=len(records),
        max_probability_error_original_added672=added_error,
        estimated_run_input_counts=counts,
        retention=retention,
        new_head_alpha=float(model.parameters["alpha"]),
        breakdown=breakdown(records),
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        scope="Frozen within-run predictions. No unseen-tool or raw audio evaluation.",
    )
    # Every comparison above raises on failure, including under python -O.
    summary["status"] = "PASS" if summary["all_original159_classes_match"] else "FAIL"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "replayed159.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(
        out / "predictions672_and_TEST224.npz",
        indices=indices,
        current=current,
        TEST_indices=np.array(test),
        sequential_TEST=sequential,
    )
    message = json.dumps(summary, indent=2, allow_nan=False)
    (out / "replay_verification.json").write_text(message + "\n")
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="Path to the archived feature bundle (not included).",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/full_replay")
    args = parser.parse_args()
    try:
        summary = replay(args.bundle.resolve(), args.output_dir.resolve())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
