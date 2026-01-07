# Task

This repo contains implementations for

- Q3: Fairness post processing using Equal Opportunity
- Q5: Cost aware model serving with confidence based routing

---

## Repository structure

src/
  q3_equal_opportunity.py
  q5_cost_aware_router.py

examples/
  q5_demo.py

README.md

---

## Q3 – Equal Opportunity Postprocessing

### What I implemented

A post processing method that adjusts prediction thresholds per protected group.

The goal is to make the true positive rate approximately equal across groups.
The model is not retrained.
Only the final decision thresholds are changed.

The function returns adjusted binary predictions.

---

### Approach

For each protected group, 

1. I look at the predicted probabilities produced by the model.
2. From these probabilities, I derive candidate thresholds.
3. For each candidate threshold, I convert probabilities into binary predictions and compute the true   positive rate.
4. I then select thresholds such that the difference in true positive rate across groups is within the given tolerance.
5. Among the valid threshold choices, I select the one that gives the highest overall accuracy.

This keeps the fairness constraint explicit and avoids changing the model itself.

---

### Edge cases

- If a group has very few positive samples, threshold adjustment for that group is skipped.
  - This avoids unstable or noisy true positive rate estimates.
- If exact parity is infeasible, the solution minimizes the maximum deviation instead of failing..
- Cases with no positives or constant predictions are handled safely without errors.

---

## Q5 – Cost Aware Model Serving Router

### What I implemented

A routing function that selects among multiple models with increasing inference cost.

Models are evaluated one at a time, starting from the cheapest.
More expensive models are only used when needed.

The router returns the final probability, the model that was used, and the total inference cost.

---

### Approach

Models are processed in ascending order of cost.

1. For each model, the function runs inference and determines confidence.
    - If the model returns both probability and confidence, the provided confidence is used.
    - If the model returns only a probability p, confidence is inferred as abs(p minus 0.5) multiplied by 2.
2. If the confidence meets the threshold, routing stops.
3. If not, inference escalates to the next model.
4. If none of the models meet the confidence threshold, the output of the most expensive model is returned.


---
### Design rationale

- Running cheaper models first minimizes expected latency.
- Confidence based escalation keeps the logic model agnostic.
- Inferring confidence from distance to 0.5 is simple and monotonic.
- Escalation continues instead of failing so that a prediction is always produced.

---

### Edge cases

- The router supports models that return either probability only or probability with confidence.
- Cases where all models have low confidence are handled by returning the final model output.
- Inference cost is accumulated correctly across all executed models.

---

## Demo

A minimal demo is included in `examples/q5_demo.py`.

The demo shows how confidence based escalation works and how total cost is accumulated.
It is included for clarity and inspection and is not required for correctness.

---

## How to run

To run the Q5 demo:

python examples/q5_demo.py

---
