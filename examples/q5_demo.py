from src.q5_Cost_router import predict_with_budget


def run_case(title, models, threshold=0.85):
    out = predict_with_budget(x={"user_id": 123}, models=models, confidence_threshold=threshold)
    print()
    print(title)
    print(out)


def cheap_confident(x):
    # prob only, high confidence 
    return 0.97


def cheap_unsure(x):
    # prob only, low confidence 
    return 0.54


def mid_confident_tuple(x):
    return 0.82, 0.90


def mid_unsure_tuple(x):
    return 0.58, 0.55


def expensive_prob_only(x):
    return 0.91


def main():
    # CASE A : cheap model is confident - stop early
    models_a = [
        {"name": "cheap", "fn": cheap_confident, "cost_ms": 5},
        {"name": "mid", "fn": mid_confident_tuple, "cost_ms": 20},
        {"name": "expensive", "fn": expensive_prob_only, "cost_ms": 80},
    ]
    run_case("CASE A: Stop early on cheap", models_a, threshold=0.85)

    # CASE B : cheap model unsure - Move to mid - stop
    models_b = [
        {"name": "cheap", "fn": cheap_unsure, "cost_ms": 5},
        {"name": "mid", "fn": mid_confident_tuple, "cost_ms": 20},
        {"name": "expensive", "fn": expensive_prob_only, "cost_ms": 80},
    ]
    run_case("CASE B: Moveto mid", models_b, threshold=0.85)

    # CASE C: cheap and mid model unsure - then expensive
    models_c = [
        {"name": "cheap", "fn": cheap_unsure, "cost_ms": 5},
        {"name": "mid", "fn": mid_unsure_tuple, "cost_ms": 20},
        {"name": "expensive", "fn": expensive_prob_only, "cost_ms": 80},
    ]
    run_case("CASE C: Fallback to expensive", models_c, threshold=0.85)


if __name__ == "__main__":
    main()
