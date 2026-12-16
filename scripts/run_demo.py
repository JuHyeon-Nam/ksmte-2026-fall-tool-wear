"""Run four authentic feature examples and compare to the archived final reference CSV."""

import csv
import json
from hashlib import sha256

import numpy as np
from predict_current import ROOT, CurrentModel, load_features


def main():
    # Check the published artifacts before using them. All NPZ loads disable pickle.
    checksums = json.loads((ROOT / "models/checksums.json").read_text())
    for name, expected in checksums.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    features, indices = load_features(ROOT / "data/demo_features.npz")
    result = CurrentModel().predict(features)
    with (ROOT / "data/demo_reference.csv").open(newline="") as stream:
        references = list(csv.DictReader(stream))
    if indices.tolist() != [int(row["index"]) for row in references]:
        raise ValueError("Sample IDs differ from the frozen references.")
    expected = np.array([[float(row[f"current_p{k}"]) for k in range(3)] for row in references])
    max_error = float(np.max(np.abs(result["probabilities"] - expected)))
    if max_error >= 1e-11 or result["stage"].tolist() != [
        int(row["current_prediction"]) for row in references
    ]:
        raise RuntimeError(f"Archived predictions did not reproduce: {max_error}")
    print("index reference prediction         p0         p1         p2 match")
    for index, row, predicted, probabilities in zip(
        indices, references, result["stage"], result["probabilities"]
    ):
        same = int(row["reference"]) == int(predicted)
        print(
            f"{index:5d} {int(row['reference']):9d} {int(predicted):10d} "
            + " ".join(f"{p:10.7f}" for p in probabilities)
            + f" {same}"
        )
    print(
        json.dumps(
            {
                "verification": "PASS",
                "examples": len(references),
                "max_probability_error": max_error,
                "class_order": [0, 1, 2],
                "scope": "Selected archived examples; no new-tool or real-time validation.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
