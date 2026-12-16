"""Inference-only numeric interface for the saved five-branch ordinal committee."""

import json
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, softmax

HERE = Path(__file__).resolve().parent
SCHEMA = {
    "canonical_manual": (624,),
    "canonical_dymn": (3072,),
    "late_echo": (29184,),
    "listener_logmel_contrast": (312,),
    "listener_dymn_contrast": (1536,),
    "exterior_and_episode_logmel": (2, 272),
    "shared_manual_views": (3, 624),
    "shared_dymn_views": (3, 3072),
    "trajectory": (224,),
}
PROFILES = {
    "random": "within_trial_stratified_random224",
}
BRANCHES = (
    "listener_contrast",
    "shared_timing_consistency",
    "exterior_half_correction",
    "trajectory_ordinal",
    "raw_ordinal",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def standardized(data, model, prefix):
    return (data - model[prefix + "_mean"]) / model[prefix + "_scale"]


def projector(data, model, prefix, scale_in=True, scale_out=True):
    x = standardized(data, model, prefix + "_in") if scale_in else data
    components = model[prefix + "_components"]
    x = x @ components.T - model[prefix + "_pc_mean"] @ components.T
    return standardized(x, model, prefix + "_out") if scale_out else x


def multinomial(data, model, name):
    return softmax(data @ model[name + "_coef"].T + model[name + "_intercept"], axis=1)


def ordinal(data, params):
    lower = params[-2] - data @ params[:-2]
    upper = lower + np.exp(params[-1])
    return np.column_stack((expit(lower), expit(upper) - expit(lower), expit(-upper)))


def standardize_input(data):
    if set(data) != set(SCHEMA):
        unknown = sorted(set(data) - set(SCHEMA))
        missing = sorted(set(SCHEMA) - set(data))
        raise ValueError(
            f"Expected exactly the acoustic feature keys. Missing {missing}; unexpected {unknown}."
        )
    out = {}
    n = None
    for key, d in SCHEMA.items():
        a = np.asarray(data[key])
        if a.shape == d:
            a = a[None, ...]
        if a.ndim != len(d) + 1 or a.shape[1:] != d or a.shape[0] < 1:
            raise ValueError(
                f"{key} expected {d} for one hole or (N, {d}) for a batch, got {a.shape}."
            )
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"{key} must contain finite numeric values.")
        if n is not None and n != len(a):
            raise ValueError(f"{key} must have the same number of holes.")
        n = len(a)
        out[key] = a.astype(np.float64, copy=False)
    return out


class Committee:
    """Load an exported profile once and predict one row or an independent batch."""

    def __init__(self, profile="random", package=None):
        if profile not in PROFILES:
            raise ValueError(f"Unknown model profile {profile!r}.")
        b = (
            Path(package)
            if package is not None
            else HERE.parent / "models/five/committee_parameters.npz"
        )
        manifest = b.with_name("bundle_manifest.json")
        receipt = json.loads(manifest.read_text())
        if receipt["bundle_sha256"] != sha(b):
            raise ValueError("Saved model package SHA-256 does not match its manifest.")
        if tuple(receipt["branch_names"]) != BRANCHES:
            raise ValueError("Branch order in the model manifest is incompatible.")
        tag = profile + "__"
        with np.load(b, allow_pickle=False) as arrays:
            self.model = {
                name.removeprefix(tag): arrays[name]
                for name in arrays.files
                if name.startswith(tag)
            }
        self.profile = profile
        self.method = receipt["profiles"][profile]["method"]
        if self.model["committee_weights"].shape != (2, len(BRANCHES)):
            raise ValueError("Invalid ordinal committee weights.")

    def _core(self, data, prefix):
        m = standardized(data["canonical_manual"], self.model, prefix + "_manual")
        c = projector(data["canonical_dymn"], self.model, prefix + "_dymn")
        return np.column_stack((m, c * (0.3 * np.sqrt(272.0 / 16.0))))

    def _branches(self, data):
        m = self.model
        n = len(data["canonical_manual"])
        core = self._core(data, "canonical")
        echo = projector(data["late_echo"], m, "echo") * np.sqrt(640.0 / 32.0)
        shared_core = np.column_stack((core, echo))
        listener_logmel = projector(data["listener_logmel_contrast"], m, "listener_mel")
        listener_dymn = projector(data["listener_dymn_contrast"], m, "listener_dymn")
        listener = multinomial(
            np.column_stack(
                (
                    shared_core,
                    0.25
                    * np.sqrt(640.0 / 32.0)
                    * np.column_stack((listener_logmel, listener_dymn)),
                )
            ),
            m,
            "listener",
        )
        sh = projector(
            data["shared_dymn_views"].reshape(3 * n, 3072),
            m,
            "consistency_dymn",
            scale_out=False,
        )
        raw = np.column_stack((data["shared_manual_views"].reshape(3 * n, 624), sh))
        x = standardized(raw, m, "consistency_combined")
        transformed = solve_triangular(m["consistency_cholesky"], x.T, lower=True).T
        consistency = multinomial(transformed, m, "consistency").reshape(n, 3, 3).mean(1)
        exterior = standardized(data["exterior_and_episode_logmel"][:, 0], m, "exterior")
        interior = standardized(data["exterior_and_episode_logmel"][:, 1], m, "exterior_inside")
        estimated_exterior = (
            exterior @ m["exterior_ridge_coef"].T + m["exterior_ridge_intercept"]
        )
        adjusted = projector(
            interior - 0.5 * estimated_exterior, m, "exterior_residual", scale_in=False
        )
        exterior_branch = multinomial(
            np.column_stack((shared_core, 0.25 * np.sqrt(672.0 / 32.0) * adjusted)),
            m,
            "exterior_head",
        )
        t = self._core(data, "trajectory_raw")
        z = projector(data["trajectory"], m, "trajectory_profile")[:, :8]
        trajectory = ordinal(
            np.column_stack((t, 0.3 * np.sqrt(640.0 / 8.0) * z)), m["trajectory_theta"]
        )
        original = ordinal(t, m["raw_theta"])
        return np.stack((listener, consistency, exterior_branch, trajectory, original), axis=0)

    def predict(self, features, include_branches=False):
        """Return probabilities and stages. Dictionary values may describe one or N holes."""
        branches = self._branches(standardize_input(features))
        # Pool P(stage >= 1) and P(stage >= 2) separately. When their order
        # is reversed, project both to their midpoint before differencing.
        stacked = np.stack(
            (branches[:, :, 1] + branches[:, :, 2], branches[:, :, 2]), axis=2
        ).transpose(1, 2, 0)
        cumulative = np.einsum("ntb,tb->nt", stacked, self.model["committee_weights"])
        repaired = cumulative[:, 0] < cumulative[:, 1]
        cumulative[repaired] = np.repeat(cumulative[repaired].mean(1, keepdims=True), 2, axis=1)
        cumulative = np.clip(cumulative, 0, 1)
        result = np.column_stack(
            (1.0 - cumulative[:, 0], cumulative[:, 0] - cumulative[:, 1], cumulative[:, 1])
        )
        if np.any(result < 0.0) or not np.allclose(result.sum(1), 1, atol=1e-12, rtol=0.0):
            raise RuntimeError("Ordinal probabilities are inconsistent.")
        output = {
            "probabilities": result,
            "stage": np.argmax(result, axis=1),
            "order_projection_applied": repaired,
        }
        return dict(output, branch_probabilities=branches) if include_branches else output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        required=True,
        type=Path,
        help="Numeric acoustics .npz for one or more holes.",
    )
    parser.add_argument(
        "--profile",
        default="random",
        choices=tuple(PROFILES),
        help="Select a fitted split explicitly or use its documented default.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="Alternate exported parameter NPZ beside its trusted manifest.",
    )
    parser.add_argument(
        "--output", type=Path, help="Write JSON to this path instead of printing."
    )
    parser.add_argument(
        "--branches",
        action="store_true",
        help="Also return the five individual branch probabilities.",
    )
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as f:
        x = {k: f[k] for k in f.files}
    result = Committee(args.profile, args.bundle).predict(x, include_branches=args.branches)
    result.update(model_profile=args.profile)
    if args.branches:
        result["branch_names"] = BRANCHES
    data = (
        json.dumps(
            result, default=lambda x: x.tolist(), ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n"
    )
    if args.output is not None:
        args.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
