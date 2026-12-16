"""Exhaustive common AREA-ordered acoustic/vision boundary discovery.

This function does not concatenate different tools' time series and never reads
old 0/1/2 labels. The caller supplies paired TRAIN photos and acoustic vectors.
Discovery labels are not independently established physical wear truth.
"""

from itertools import combinations
import math
import numpy as np

ENGINE_VERSION = "area_contiguous_exhaustive_v1"


def _failure(k, reason, common):
    return dict(
        common,
        feasible=False,
        reason=reason,
        k=int(k),
        thresholds=None,
        labels=None,
        sorted_labels=None,
        centroids=None,
        support=None,
        objective=None,
        objective_audio_normalized=None,
        objective_audio_global_normalized=None,
        objective_audio_within_tool_normalized=None,
        objective_logarea_normalized=None,
        audio_SSE=None,
        audio_global_SSE=None,
        audio_SSE_by_tool=None,
        logarea_SSE=None,
        feasible_candidate_count=0,
        candidate_objectives=[],
    )


def fit_boundaries(
    areas, z, tools, k=3, vision_weight=1.0, min_per_tool=2, audio_cost="within_tool"
):
    """Return the exact best contiguous partition of sorted observed TRAIN area.

    Primary acoustic cost is mean_over_tools(sum_stage SSE(stage,tool)/SST(tool)).
    ``audio_cost='global'`` is the pooled acousticSSE/acousticSST sensitivity.
    Add lambda*log(area)_SSE/log(area)_SST, globally for the visual term.
    Zero-SST modalities contribute0, with an explicit constant-data flag.
    ``vision_weight='vision_only'`` or +inf ignores the acoustic term.
    Each segment must contain >=min_per_tool observations from EVERY tool in
    this TRAIN call. Equal area values cannot be split. Exact objective ties
    choose lexicographically earlier sorted cut positions. No current-data fit
    occurs on module import, and no preprocessing is fitted here.
    """
    a = np.asarray(areas, dtype=np.float64)
    x = np.asarray(z, dtype=np.float64)
    t = np.asarray(tools)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("areas must be a nonempty1D array.")
    if x.ndim != 2 or x.shape[0] != len(a) or x.shape[1] == 0:
        raise ValueError("z must be N by positive feature dimension.")
    if t.ndim != 1 or len(t) != len(a):
        raise ValueError("tools must have one identity per observation.")
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError(
            "Areas must be observed finite positive values; zero/missing masks are not stage0."
        )
    if not np.isfinite(x).all():
        raise ValueError("Acoustic vectors must be finite; no row is silently dropped.")
    if audio_cost not in ["within_tool", "global"]:
        raise ValueError("audio_cost must be within_tool or global.")
    if any(v is None or str(v) == "" for v in t.tolist()):
        raise ValueError("Tool identities cannot be missing.")
    if isinstance(k, bool) or int(k) != k or not 1 <= int(k) <= 4:
        raise ValueError("Fixed discovery scope supports integerK1..4.")
    if (
        isinstance(min_per_tool, bool)
        or int(min_per_tool) != min_per_tool
        or int(min_per_tool) < 1
    ):
        raise ValueError("min_per_tool must be a positive integer.")
    k = int(k)
    min_per_tool = int(min_per_tool)
    vision_only = isinstance(vision_weight, str) and vision_weight == "vision_only"
    if isinstance(vision_weight, str) and not vision_only:
        raise ValueError("The only named vision weight is vision_only.")
    if not vision_only:
        weight = float(vision_weight)
        if math.isnan(weight) or weight < 0 or weight == -math.inf:
            raise ValueError("vision_weight must be nonnegative or positiveinf.")
        vision_only = weight == math.inf
    else:
        weight = math.inf
    tool_ids = sorted({str(v) for v in t.tolist()})
    t = np.array([str(v) for v in t.tolist()])
    order = np.argsort(a, kind="stable")
    aa = a[order]
    xx = x[order]
    tt = t[order]
    vv = np.log(aa)
    n, d = xx.shape
    # Global centering preserves every within-segment SSE while reducing
    # cancellation from large feature offsets in the prefix-sum formula.
    centered = xx - xx.mean(axis=0)
    lv = vv - vv.mean()
    px = np.vstack([np.zeros((1, d)), np.cumsum(centered, axis=0)])
    px2 = np.r_[0.0, np.cumsum(np.einsum("ij,ij->i", centered, centered))]
    pv = np.r_[0.0, np.cumsum(lv)]
    pv2 = np.r_[0.0, np.cumsum(lv * lv)]
    audio_sst = float(np.einsum("ij,ij->", centered, centered))
    vision_sst = float(lv @ lv)
    if not np.isfinite(audio_sst) or not np.isfinite(vision_sst):
        raise ValueError("Input dynamic range overflows SSE; scale TRAIN features first.")
    audio_constant = audio_sst == 0.0
    vision_constant = vision_sst == 0.0
    counts = np.column_stack([tt == tool for tool in tool_ids]).astype(int)
    pc = np.vstack([np.zeros((1, len(tool_ids)), int), np.cumsum(counts, axis=0)])
    # Center within each TRAIN tool before prefix arithmetic. This preserves
    # within-tool SSE and removes recording offsets without mixing tool chains.
    tool_prefix = []
    tool_square_prefix = []
    tool_sst = []
    for tool in tool_ids:
        mask = tt == tool
        wcenter = np.zeros_like(xx)
        wcenter[mask] = xx[mask] - xx[mask].mean(0)
        tool_prefix.append(np.vstack([np.zeros((1, d)), np.cumsum(wcenter, axis=0)]))
        squares = np.einsum("ij,ij->i", wcenter, wcenter)
        tool_square_prefix.append(np.r_[0.0, np.cumsum(squares)])
        tool_sst.append(float(squares.sum()))
    tool_sst = np.array(tool_sst, float)
    if not np.isfinite(tool_sst).all():
        raise ValueError("Within-tool acoustic SSE overflows; scale TRAIN features first.")
    admissible = [j for j in range(1, n) if aa[j - 1] < aa[j]]
    common = {
        "engine_version": ENGINE_VERSION,
        "n_observed_photos": n,
        "acoustic_dimension": d,
        "tool_ids": tool_ids,
        "sort_order": order,
        "sorted_areas": aa,
        "sorted_tools": tt,
        "min_per_tool_per_segment": min_per_tool,
        "vision_weight": None if vision_only else weight,
        "vision_only": vision_only,
        "audio_cost": audio_cost,
        "audio_SST": audio_sst,
        "audio_SST_by_tool": {tool: float(v) for tool, v in zip(tool_ids, tool_sst)},
        "logarea_SST": vision_sst,
        "audio_constant_no_separation_evidence": audio_constant,
        "within_tool_audio_constant_no_progression_evidence": bool(np.all(tool_sst == 0)),
        "constant_tool_audio_contribution": "0_in_mean_over_all_TRAINtools",
        "logarea_constant_no_separation_evidence": vision_constant,
        "normalization": "Primary:mean_tool(SSEwithin_stage_tool/SST_tool);sensitivity:globalSSE/globalSST;vision:globallogareaSSE/SST",
        "ordered_axis": "observedTRAINarea_not_concatenatedtooltime",
        "old_labels_read": False,
        "labels_are_discovered_common_area_bins_not_physical_truth": True,
        "stage0_does_not_mean_unworn": True,
        "vision_separation_not_independent_validation": True,
        "held_photo_or_audio_read_by_engine": False,
        "all_input_rows_retained": True,
        "candidate_total_count": math.comb(len(admissible), k - 1)
        if len(admissible) >= k - 1
        else 0,
    }
    if any(int(np.sum(t == tool)) < k * min_per_tool for tool in tool_ids):
        return _failure(
            k, "Not enough observations per TRAINtool forKsegments under fixed minimum.", common
        )
    if len(admissible) < k - 1:
        return _failure(
            k,
            "Too few distinct area values; equal areas cannot be assigned to different bins.",
            common,
        )
    segment = {}
    for left in range(n):
        for right in range(left + 1, n + 1):
            support = pc[right] - pc[left]
            if np.any(support < min_per_tool):
                continue
            m = right - left
            sx = px[right] - px[left]
            sv = pv[right] - pv[left]
            sa = float(max(0.0, px2[right] - px2[left] - float(sx @ sx) / m))
            ss = float(max(0.0, pv2[right] - pv2[left] - sv * sv / m))
            within = []
            for j in range(len(tool_ids)):
                sxj = tool_prefix[j][right] - tool_prefix[j][left]
                within.append(
                    float(
                        max(
                            0.0,
                            tool_square_prefix[j][right]
                            - tool_square_prefix[j][left]
                            - float(sxj @ sxj) / int(support[j]),
                        )
                    )
                )
            segment[left, right] = (sa, ss, support, np.array(within))
    candidates = []
    for cuts in combinations(admissible, k - 1):
        bounds = (0, *cuts, n)
        pieces = [(bounds[j], bounds[j + 1]) for j in range(k)]
        if any(q not in segment for q in pieces):
            continue
        sa = sum(segment[q][0] for q in pieces)
        sv = sum(segment[q][1] for q in pieces)
        wt = sum((segment[q][3] for q in pieces), np.zeros(len(tool_ids)))
        ng = sa / audio_sst if audio_sst > 0 else 0.0
        nw = float(np.divide(wt, tool_sst, out=np.zeros_like(wt), where=tool_sst > 0).mean())
        na = nw if audio_cost == "within_tool" else ng
        nv = sv / vision_sst if vision_sst > 0 else 0.0
        objective = nv if vision_only else na + weight * nv
        candidates.append(
            {
                "cut_positions": tuple(int(j) for j in cuts),
                "objective": float(objective),
                "audio_normalized": float(na),
                "audio_global_normalized": float(ng),
                "audio_within_tool_normalized": float(nw),
                "logarea_normalized": float(nv),
                "audio_global_SSE": float(sa),
                "audio_SSE_by_tool": {tool: float(v) for tool, v in zip(tool_ids, wt)},
                "logarea_SSE": float(sv),
            }
        )
    common["feasible_candidate_count"] = len(candidates)
    if not candidates:
        return _failure(
            k,
            "No area-contiguous partition satisfies every TRAINtool minimum; constraints were not relaxed.",
            common,
        )
    candidates.sort(key=lambda r: (r["objective"], r["cut_positions"]))
    best = candidates[0]
    cuts = best["cut_positions"]
    bounds = (0, *cuts, n)
    thresholds = []
    adjusted = []
    for cut in cuts:
        left, right = float(aa[cut - 1]), float(aa[cut])
        mid = left + (right - left) / 2.0
        changed = False
        if mid <= left:
            mid = float(np.nextafter(left, right))
            changed = True
        assert left < mid <= right
        thresholds.append(mid)
        adjusted.append(changed)
    thresholds = np.array(thresholds, float)
    sorted_labels = np.empty(n, int)
    audio_centers = []
    audio_by_tool = {tool: [] for tool in tool_ids}
    log_centers = []
    raw_centers = []
    support = []
    for stage in range(k):
        left, right = bounds[stage : stage + 2]
        sorted_labels[left:right] = stage
        audio_centers.append(xx[left:right].mean(0))
        log_centers.append(float(vv[left:right].mean()))
        raw_centers.append(float(aa[left:right].mean()))
        per = {tool: int(np.sum(tt[left:right] == tool)) for tool in tool_ids}
        assert min(per.values()) >= min_per_tool
        for tool in tool_ids:
            audio_by_tool[tool].append(xx[left:right][tt[left:right] == tool].mean(0))
        support.append(
            {
                "stage": stage,
                "total": right - left,
                "per_tool": per,
                "sorted_start": left,
                "sorted_stop_exclusive": right,
                "area_min": float(aa[left]),
                "area_max": float(aa[right - 1]),
            }
        )
    labels = np.empty(n, int)
    labels[order] = sorted_labels
    assert np.array_equal(np.searchsorted(thresholds, a, side="right"), labels)
    return dict(
        common,
        feasible=True,
        reason=None,
        k=k,
        thresholds=thresholds,
        threshold_midpoint_rounding_adjusted=adjusted,
        labels=labels,
        sorted_labels=sorted_labels,
        centroids={
            "audio": np.array(audio_centers),
            "audio_global": np.array(audio_centers),
            "audio_by_tool": {tool: np.array(v) for tool, v in audio_by_tool.items()},
            "logarea": np.array(log_centers),
            "area_arithmetic": np.array(raw_centers),
            "area_geometric": np.exp(log_centers),
        },
        support=support,
        objective=best["objective"],
        objective_audio_normalized=best["audio_normalized"],
        objective_audio_global_normalized=best["audio_global_normalized"],
        objective_audio_within_tool_normalized=best["audio_within_tool_normalized"],
        objective_logarea_normalized=best["logarea_normalized"],
        audio_SSE=best["audio_global_SSE"]
        if audio_cost == "global"
        else sum(best["audio_SSE_by_tool"].values()),
        audio_global_SSE=best["audio_global_SSE"],
        audio_SSE_by_tool=best["audio_SSE_by_tool"],
        logarea_SSE=best["logarea_SSE"],
        cut_positions=np.array(cuts, int),
        objective_gap_second_best=None
        if len(candidates) == 1
        else candidates[1]["objective"] - best["objective"],
        near_optimal_partition_count_atol1e10=sum(
            abs(r["objective"] - best["objective"]) <= 1e-10 for r in candidates
        ),
        near_optimal_absolute_tolerance=1e-10,
        candidate_objectives=candidates,
    )
