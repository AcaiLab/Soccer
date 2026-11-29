# Week 8 -- Adonay Zeru: commentary from the classifier, hedged by confidence

The commentary generator now takes the event type only from the classifier's prediction, plus
pre-match facts (teams, venue, referee). Each line is said plainly, hedged ("it looks like ...") or
replaced by a neutral line, depending on the model's confidence. Cut-offs are picked on validation
predictions only (80% and 50% validation accuracy).

## Your parts of the code
- `soccer/commentary.py`: `pre_match_context`, `add_referee`, `hedge`, `NEUTRAL_LINE`, and the paraphrase pools.
- `scripts/commentary_from_events.py`: the whole script (`pick_thresholds`, `tier_of`, `generate_for_match`).
- `soccer/evaluation.py`: `prediction_rows(..., probs=...)` adds `confidence`, `pred2`, `confidence2`.
- `tests/test_selection.py`: `test_prediction_rows_add_confidence_and_runner_up`.
- `changes.patch`: the full diff of these files.

## Results
`results/commentary_demo/`: generated commentary for test games 286 and 177 (contains real team and
referee names -- keep it out of git).

Test set, seed 42 (2,310 events):
| Tier | Share | Accuracy |
|---|---|---|
| Plain | 19.4% | 81.2% |
| Hedged | 70.5% | 47.0% |
| Neutral | 10.1% | 27.8% |
| All | 100% | 51.6% |
