import math
import numpy as np


def float_array(values):
    p = np.asarray(values, dtype=float)
    # treat NaN/inf as neutral
    p[~np.isfinite(p)] = 0.5
    return np.clip(p, 0.0, 1.0)


def cutoff_for_tpr(pos_probs_sorted: np.ndarray, target_tpr: float):
    # keep ~target_tpr of positives above the cutoff
    m = pos_probs_sorted.size
    if m == 0:
        return 0.5

    k = int(math.floor((1.0 - target_tpr) * m))
    k = max(0, min(k, m - 1))
    return float(pos_probs_sorted[k])


def enforce_equal_opportunity(y_true, y_pred_proba, group, tolerance: float = 0.02):
    y = np.asarray(y_true, dtype=int)
    probs = float_array(y_pred_proba)
    grp = np.asarray(group)

    if y.shape[0] != probs.shape[0] or y.shape[0] != grp.shape[0]:
        raise ValueError("y_true, y_pred_proba, and group should have the same length")

    n = y.shape[0]
    if n == 0:
        return np.array([], dtype=int)

    base_thr = 0.50
    # not enough positives to tune, use the baseline threshold
    min_pos = 20

    group_vals = np.unique(grp)

    # baseline predictions 
    base_pred = (probs >= base_thr).astype(int)
    base_acc = float((base_pred == y).mean())

    group_info = {}
    tuned_groups = []

    for gv in group_vals:
        in_group = (grp == gv)
        pos_in_group = in_group & (y == 1)
        pos_count = int(pos_in_group.sum())

        info = {
            "mask": in_group,
            "pos_mask": pos_in_group,
            "pos_count": pos_count,
        }

        if pos_count >= min_pos:
            info["pos_sorted"] = np.sort(probs[pos_in_group])
            info["base_tpr"] = float(base_pred[pos_in_group].mean())
            tuned_groups.append(gv)

        group_info[gv] = info

    if len(tuned_groups) <= 1:
        return base_pred.astype(int)

    base_tprs = [group_info[gv]["base_tpr"] for gv in tuned_groups]
    base_min = float(min(base_tprs))
    base_max = float(max(base_tprs))

    # if already within tolerance at baseline no change
    if (base_max - base_min) <= tolerance:
        return base_pred.astype(int)

    min_pos_count = min(group_info[gv]["pos_count"] for gv in tuned_groups)

    low_i = int(math.ceil(base_min * min_pos_count))
    high_i = int(math.floor(base_max * min_pos_count))
    low_i = max(0, min(low_i, min_pos_count))
    high_i = max(0, min(high_i, min_pos_count))
    if low_i > high_i:
        low_i, high_i = high_i, low_i

    targets = [i / min_pos_count for i in range(low_i, high_i + 1)]
    if not targets:
        targets = [base_min]

    # track two options:
    # - best_overall: fallback if nothing meets tolerance
    # - best_fair: best accuracy within tolerance

    best_overall_pred = base_pred
    best_overall_acc = base_acc
    best_overall_gap = float("inf")

    best_fair_pred = None
    best_fair_acc = -1.0
    best_fair_gap = float("inf")

    for target in targets:
        pred = np.zeros(n, dtype=int)

        # per-group thresholding 
        for gv in group_vals:
            info = group_info[gv]
            m = info["mask"]

            if "pos_sorted" in info:
                thr = cutoff_for_tpr(info["pos_sorted"], target)
            else:
                thr = base_thr

            pred[m] = (probs[m] >= thr).astype(int)

        acc = float((pred == y).mean())

        # gap computed onover tuned groups 
        tprs = []
        for gv in tuned_groups:
            pm = group_info[gv]["pos_mask"]
            if int(pm.sum()) == 0:
                continue
            tprs.append(float(pred[pm].mean()))

        gap = 0.0 if len(tprs) <= 1 else float(max(tprs) - min(tprs))

        # update overall best (fallback)
        if acc > best_overall_acc or (acc == best_overall_acc and gap < best_overall_gap):
            best_overall_pred = pred
            best_overall_acc = acc
            best_overall_gap = gap

        # update fairness satisfying best
        if gap <= tolerance:
            if acc > best_fair_acc or (acc == best_fair_acc and gap < best_fair_gap):
                best_fair_pred = pred
                best_fair_acc = acc
                best_fair_gap = gap

    if best_fair_pred is not None:
        return best_fair_pred.astype(int)

    return best_overall_pred.astype(int)
