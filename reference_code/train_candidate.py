from pathlib import Path
import os, sys, json, hashlib, time

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
H = Path(__file__).resolve().parent
F = H.parents[1]
D = F / "model_continuation_20261202_round4/expanded_test_reset_20261203"
S = "within_trial_stratified_random224"
B = D / "noon_transfer_capacity_20261204/long_interval_soft_ordinal"
import numpy as np, pandas as pd, joblib
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    log_loss,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from threadpoolctl import threadpool_limits

read = lambda p: json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# Compare 34 and 48 mel bands with the same fixed encoders and split.
# Choose the extra classifier and blend on CAL. The same TEST labels were
# evaluated in earlier experiments, so this is not an independent blind trial.
plan = dict(
    candidate=(
        "All48native0–24kHzmelbanks replacingselected34banks inmanualbranch; "
        "unchangedcross352,frozenDyMN16,frozenfive-expertcommittee,sequentialrule. Also "
        "matched34bankcontrol trainedidentically."
    ),
    fixed_split=S,
    feature_scales_fit_on=392,
    hard_labelled=218,
    training_regimes=["hard", "area_linear_prior"],
    C_grid=[1, 10, 100, 1000],
    blend_alpha_grid=[0, 0.1, 0.25, 0.5, 1],
    selection=(
        "Choose C/regimebyCALlogloss separatelyfor34and48,thenchooseblendalphabyCALlogloss,"
        " tiespreferloweralpha. TESTlabelsnotreaduntilselection/predictionsSHAcommit. "
        "Same159historicallyreusedTESTreferences; notrealindependentnewtest. No "
        "split,label,boundary,filter,timing,orCNNweightschanged."
    ),
    CNN_body_updates=0,
)
write(H / "training_plan.json", plan)
bundle = joblib.load(D / "train_only_sources" / f"{S}.joblib")
source = [r for r in read(B / "source_scopes.json") if r["name"] == S][0]
ledger = read(B / "interval_receipts.json")[S]
with np.load(H / "fullband_manual672.npz") as z:
    indices = z["indices"]
    low = np.c_[z["manual272"], z["cross352"]]
    wide = np.c_[z["manual384"], z["cross352"]]
    cnn = z["CNN3072"]
lookup = {int(i): j for j, i in enumerate(indices)}
Fids = np.asarray(source["fit"])
hard = np.asarray(bundle["training"]["ix"])
yy = np.asarray(bundle["training"]["y"])
ww = np.asarray(bundle["training"]["weights"])
cal = np.asarray(bundle["calibration_ix"])
test = np.array([448 * (int(k[0][-1]) - 1) + int(k[1]) - 1 for k in bundle["test_keys"]])
assert set(Fids).isdisjoint(cal) and set(Fids).isdisjoint(test) and set(cal).isdisjoint(test)
assert len(Fids) == 392 and len(cal) == 56 and len(test) == 224
trpos = [lookup[int(i)] for i in Fids]
hardpos = np.asarray([lookup[int(i)] for i in hard])
calpos = np.asarray([lookup[int(i)] for i in cal])
testpos = np.asarray([lookup[int(i)] for i in test])
cc = bundle["front"]["CNN_PC_scaler"].transform(
    bundle["front"]["CNN_PCA16"].transform(bundle["front"]["CNN_scaler"].transform(cnn))
) * (0.3 * np.sqrt(272 / 16))
# Keep the original soft-target rule and total weight for area_linear_prior.
softids = []
softy = []
softw = []
for gap, rec in zip(source["gaps"], ledger["gaps"]["area_linear_prior"]):
    assert gap["interior"] == rec["ids"]
    ps = np.asarray(rec["p_high"])
    ids = np.asarray(rec["ids"])
    for stage, z in [(gap["yl"], 1 - ps), (gap["yr"], ps)]:
        good = z > 1e-12
        softids.extend(ids[good])
        softy.extend(np.full(good.sum(), stage))
        softw.extend(z[good] / len(ids))
allids = np.r_[hard, np.asarray(softids, dtype=int)]
ally = np.r_[yy, np.asarray(softy, dtype=int)]
allw = np.r_[ww, softw]
allw *= ww.sum() / allw.sum()
assert set(allids) <= set(Fids)
assert len(set(softids)) == 125
calrefs = read(D / "CAL_reference_rows.json")["rows"]
calgrade = {
    448 * (int(r["tool_id"][-1]) - 1) + int(r["hole_id"]) - 1: int(r["reference_stage"])
    for r in calrefs
    if r["split_id"] == S and r["reference_stage"] is not None
}
calgradepos = np.array([lookup[i] for i in calgrade])
cy = np.array(list(calgrade.values()))
base = read(B / "all_five/numeric_five.json")
base = {int(r["ix"]): np.array(r["p"]["area_linear_prior"]) for r in base if r["scope"] == S}
basecal = np.array([base[i] for i in calgrade])
baseall = np.array([base[i] for i in np.r_[cal, test]])
models = {}
pred = {}
selection = []
selected = {}
start = time.monotonic()
with threadpool_limits(limits=1):
    for bandwidth, raw in [("34", low), ("48", wide)]:
        scaler = StandardScaler().fit(raw[trpos])
        X = np.c_[scaler.transform(raw), cc]
        for regime in ["hard", "area_linear_prior"]:
            ids, y, w = (hard, yy, ww) if regime == "hard" else (allids, ally, allw)
            pos = np.array([lookup[int(i)] for i in ids])
            for C in [1, 10, 100, 1000]:
                name = f"mel{bandwidth}_{regime}_C{C}"
                clf = LogisticRegression(C=C, max_iter=3000, tol=1e-6, solver="lbfgs")
                clf.fit(X[pos], y, sample_weight=w)
                pp = clf.predict_proba(X)
                loss = float(log_loss(cy, pp[calgradepos], labels=[0, 1, 2]))
                selection.append(
                    dict(
                        name=name,
                        banks=int(bandwidth),
                        regime=regime,
                        C=C,
                        cal_n=len(cy),
                        cal_logloss=loss,
                        cal_accuracy=float(np.mean(cy == pp[calgradepos].argmax(1))),
                        n_train_unique=len(set(ids)),
                        fit_rows=len(ids),
                        iterations=int(clf.n_iter_[0]),
                    )
                )
                models[name] = dict(
                    scaler=scaler,
                    classifier=clf,
                    feature_dimension=X.shape[1],
                    source_bundle_SHA=sha(D / "train_only_sources" / f"{S}.joblib"),
                )
                pred[name] = pp
        best = min(
            [r for r in selection if r["banks"] == int(bandwidth)],
            key=lambda r: (r["cal_logloss"], r["C"], r["regime"]),
        )
        for alpha in [0, 0.1, 0.25, 0.5, 1]:
            mixed = (1 - alpha) * basecal + alpha * pred[best["name"]][calgradepos]
            loss = float(log_loss(cy, mixed, labels=[0, 1, 2]))
            best.setdefault("blend_search", []).append(
                dict(
                    alpha=alpha,
                    cal_logloss=loss,
                    cal_accuracy=float(np.mean(cy == mixed.argmax(1))),
                )
            )
        blend = min(best["blend_search"], key=lambda r: (r["cal_logloss"], r["alpha"]))
        selected[bandwidth] = dict(
            name=best["name"],
            alpha=blend["alpha"],
            cal_logloss=blend["cal_logloss"],
            head_cal_logloss=best["cal_logloss"],
        )
# Save all predictions before loading the held-out labels.
np.savez_compressed(H / "candidate_predictions_BEFORE_TEST.npz", indices=indices, **pred)
pd.DataFrame([{k: v for k, v in r.items() if k != "blend_search"} for r in selection]).to_csv(
    H / "calibration_selection_all_models.csv", index=False
)
joblib.dump(models, H / "fullband_candidate_models.joblib", compress=3)
write(
    H / "selection_lock_BEFORE_TEST.json",
    dict(
        selected=selected,
        numeric_sha256=sha(H / "candidate_predictions_BEFORE_TEST.npz"),
        calibration_selection=selection,
        TEST_reference_file_read=False,
        training_time_seconds=time.monotonic() - start,
        source_indices_unchanged=True,
        new_CNN_fits=0,
    ),
)
# Reuse the fixed 159 reference holes for comparison across methods.
tref = read(D / "TEST_reference_rows.json")["rows"]
grade = {
    448 * (int(r["tool_id"][-1]) - 1) + int(r["hole_id"]) - 1: int(r["reference_stage"])
    for r in tref
    if r["split_id"] == S and r["reference_stage"] is not None
}
assert len(grade) == 159 and set(grade) <= set(test)
acq = read(D / "acquisition_session_provenance_20261204/hole_time_manifest.json")
runs = {
    448 * (int(r["tool"][-1]) - 1) + int(r["hole"]) - 1: r["estimated_operating_run"]
    for r in acq
}


def smooth(pp):
    output = {}
    for run in sorted(set(runs[int(i)] for i in test)):
        ids = sorted(int(i) for i in test if runs[int(i)] == run)
        state = None
        for i in ids:
            p = pp[i]
            logs = np.log(np.maximum(p, 1e-12))
            state = logs if state is None else (0.5**0.5) * state + (1 - 0.5**0.5) * logs
            output[i] = softmax(state)
    return output


methods = {"frozen_five_single": base, "frozen_five_past": smooth(base)}
for bw, sel in selected.items():
    p = {int(i): pred[sel["name"]][lookup[int(i)]] for i in test}
    alpha = sel["alpha"]
    mix = {i: (1 - alpha) * base[i] + alpha * p[i] for i in test}
    methods[f"mel{bw}_head_single"] = p
    methods[f"mel{bw}_committee_single"] = mix
    methods[f"mel{bw}_committee_past"] = smooth(mix)
y = np.array(list(grade.values()))
metrics = []
detail = []
for name, pp in methods.items():
    prob = np.array([pp[i] for i in grade])
    guess = prob.argmax(1)
    cm = confusion_matrix(y, guess, labels=[0, 1, 2])
    metrics.append(
        dict(
            method=name,
            n=159,
            correct=int(cm.trace()),
            accuracy=float(np.mean(guess == y)),
            balanced_accuracy=float(balanced_accuracy_score(y, guess)),
            macro_f1=float(f1_score(y, guess, average="macro")),
            log_loss=float(log_loss(y, prob, labels=[0, 1, 2])),
            confusion=cm.tolist(),
        )
    )
    for i, g, p in zip(grade, y, prob):
        detail.append(
            dict(
                method=name,
                index=i,
                tool="tool" + str(i // 448 + 1),
                hole=i % 448 + 1,
                reference=int(g),
                prediction=int(p.argmax()),
                p0=float(p[0]),
                p1=float(p[1]),
                p2=float(p[2]),
            )
        )
pd.DataFrame(detail).to_csv(H / "same159_predictions.csv", index=False)
pd.DataFrame([{k: v for k, v in r.items() if k != "confusion"} for r in metrics]).to_csv(
    H / "same159_metrics.csv", index=False
)
write(
    H / "candidate_results.json",
    dict(
        selected=selected,
        metrics=metrics,
        gradeable_test=159,
        assigned_test=224,
        cal_gradeable=len(cy),
        fixed_historical_reused_split_not_prospective=True,
        CALselection_only=True,
        split_or_target_changes=0,
        new_CNN_training=0,
        fullbandmanual_retrained=True,
        all_original_five_experts_kept=True,
        only_extra_new_LR_expert_ensembled=True,
        not_an_allfive_fullbandretrain=True,
        relative_CNN_feature_scale_preserved=True,
    ),
)
print(json.dumps(dict(selected=selected, metrics=metrics), indent=2))
