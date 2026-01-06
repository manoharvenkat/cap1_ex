import math
from typing import Any, Dict, List, Optional, Tuple


def to_float(value: Any):
    # conversion to a finite float
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def clip01(x: float):
    # clamp float into [0, 1] range
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def confidence_from_prob(prob: float):
    # prob 0.5 - 0.0 confidence 
    # prob 0 or 1 -> 1.0 confidence 
    return clip01(abs(prob - 0.5) * 2.0)


def parse_model_output(raw: Any):
    # two output modes:
    #  A) (prob, conf)
    #  B) prob only 
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        prob = to_float(raw[0])
        conf = to_float(raw[1])

        # invalid probability - unusable output
        if prob is None:
            return None, None

        # normalize probability into [0, 1]
        prob = clip01(prob)

        # if confidence missing/invalid, infer it from prob
        if conf is None:
            conf = confidence_from_prob(prob)
        else:
            conf = clip01(conf)

        return prob, conf

    # prob only mode
    prob = to_float(raw)
    if prob is None:
        return None, None

    prob = clip01(prob)
    return prob, confidence_from_prob(prob)


def predict_with_budget(x: Any,models: List[Dict[str, Any]],confidence_threshold: float = 0.85,):

    # starts with cheaper models and moves up only if the confidence is low.

    if not models:
        raise ValueError("models must be a non empty list")

    thr = to_float(confidence_threshold)
    if thr is None or thr < 0.0 or thr > 1.0:
        raise ValueError("confidence_threshold must be a float in [0, 1]")

    total_cost_ms = 0
    last_idx = len(models) - 1

    for i, model in enumerate(models):
        name = model.get("name") or f"model_{i}"
        fn = model.get("fn")

        if not callable(fn):
            raise ValueError(f"model '{name}' fn is not callable")

        # cost accounting for total latency
        try:
            cost_ms = int(model.get("cost_ms", 0) or 0)
        except (TypeError, ValueError):
            raise ValueError(f"model '{name}' has invalid cost_ms: {model.get('cost_ms')!r}")

        if cost_ms < 0:
            cost_ms = 0

        # run the model and the cost
        raw_out = fn(x)
        total_cost_ms += cost_ms

        prob, conf = parse_model_output(raw_out)

        # invalid output - try the next model
        if prob is None or conf is None:
            if i == last_idx:
                raise ValueError(f"last model '{name}' returned invalid output: {raw_out!r}")
            continue

        # stop early if confidence is good
        if conf >= thr or i == last_idx:
            return {
                "prob": float(prob),
                "model_used": str(name),
                "total_cost_ms": int(total_cost_ms),
            }

    # loop returns on the last model
    raise RuntimeError("failed to produce a prediction")
