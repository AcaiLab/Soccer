import math

import numpy as np
import pandas as pd
import pytest
from commentary_error_eval import cross_fit, key_event_outcomes, score_lines, severity, summarise, to_lines
from commentary_from_events import choose_policy, line_text, local_cutoff, tier_for

POLICY = {"plain": 0.8, "hedge": 0.5, "plain_key": None, "two": None, "referee_on": ("plain",)}


def frame(rows):
    cols = ["seed", "game", "half", "event_tag", "label", "pred", "confidence", "pred2", "confidence2"]
    return pd.DataFrame([r + (None, None) if len(r) == 7 else r for r in rows], columns=cols)


def test_events_at_one_time_become_one_line_right_if_either_label_matches():
    lines = to_lines(frame([
        (42, 1, 1, "10-00.000", "foul_with_no_card", "yellow_card", 0.9),
        (42, 1, 1, "10-00.000", "yellow_card", "yellow_card", 0.9),
        (42, 1, 1, "12-00.000", "corner", "goal", 0.9),
    ]))
    assert len(lines) == 2
    scored = score_lines(lines, None)  # no cut-offs: everything is said plainly
    assert scored.correct.tolist() == [True, False]
    assert scored.tier.tolist() == ["plain", "plain"]


@pytest.mark.parametrize("claim, truth, expected", [
    ("lead_to_corner", {"corner"}, "same_incident"),
    ("penalty", {"foul_lead_to_penalty"}, "same_incident"),
    ("goal", {"shot_off_target"}, "false_key_event"),
    ("yellow_card", {"red_card"}, "false_key_event"),
    ("clearance", {"goal"}, "missed_key_event"),
    ("clearance", {"ball_possession"}, "routine_mixup"),
])
def test_severity(claim, truth, expected):
    assert severity(claim, frozenset(truth)) == expected


def test_tiers_follow_the_cut_offs_and_rates_add_up():
    lines = to_lines(frame([
        (42, 1, 1, "01-00.000", "goal", "goal", 0.95),             # plain, right
        (42, 1, 1, "02-00.000", "corner", "goal", 0.90),           # plain, wrong: misleading
        (42, 1, 1, "03-00.000", "corner", "lead_to_corner", 0.6),  # hedged, wrong
        (42, 1, 1, "04-00.000", "goal", "clearance", 0.2),         # silent
    ]))
    scored = score_lines(lines, POLICY)
    s = summarise(scored)
    assert s["plain"]["mean"] == 0.5 and s["hedged"]["mean"] == 0.25 and s["neutral"]["mean"] == 0.25
    assert s["misleading"]["mean"] == 0.25 and s["misleading_false_key_event"]["mean"] == 0.25
    assert s["wrong_hedged"]["mean"] == 0.25
    key = key_event_outcomes(scored).set_index("event").loc["goal"]
    assert key.said_plainly == 0.5 and key.left_unsaid == 0.5


def test_two_options_line_is_right_if_either_guess_is_and_names_no_referee():
    policy = {**POLICY, "two": 0.5}
    lines = to_lines(frame([
        (42, 1, 1, "01-00.000", "yellow_card", "foul_with_no_card", 0.3, "yellow_card", 0.3),  # right via guess 2
        (42, 1, 1, "02-00.000", "goal", "foul_with_no_card", 0.3, "yellow_card", 0.3),         # both wrong
        (42, 1, 1, "03-00.000", "goal", "clearance", 0.2, "corner", 0.1),                      # too unsure: silent
    ]))
    scored = score_lines(lines, policy)
    assert scored.tier.tolist() == ["two_options", "two_options", "neutral"]
    assert scored.correct.tolist()[:2] == [True, False]
    assert not scored.false_referee.any()  # referee named on plain lines only
    text = line_text("foul_with_no_card", "yellow_card", "two_options", "A. Referee")
    assert text["expert"] == ("It looks like the referee has called a foul, "
                              "or possibly the referee has shown a yellow card.")


def test_referee_named_only_on_plain_lines():
    assert "A. Referee" in line_text("yellow_card", None, "plain", "A. Referee")["beginner"]
    assert "A. Referee" not in line_text("yellow_card", None, "hedged", "A. Referee")["beginner"]


def test_key_events_need_the_higher_bar():
    policy = {**POLICY, "plain_key": 0.95}
    assert tier_for("corner", 0.9, None, policy) == "plain"
    assert tier_for("goal", 0.9, None, policy) == "hedged"
    assert tier_for("goal", 0.96, None, policy) == "plain"


def test_local_cutoff_stops_where_the_model_is_mostly_wrong():
    # Right at confidence >= 0.5, wrong below; the running average above 0.2 is still over 50%,
    # so the old (cumulative) rule would hedge everything, the local rule only from 0.5 up.
    conf = np.linspace(0.2, 1.0, 81)
    correct = conf >= 0.5
    assert local_cutoff(conf, correct, 0.5) == pytest.approx(0.5)
    assert local_cutoff(conf, np.zeros_like(conf), 0.5) == math.inf


def test_choose_policy_on_validation_rows():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 2000)
    right = rng.uniform(0, 1, 2000) < conf  # calibrated: right with probability = confidence
    val = pd.DataFrame({"label": "goal", "pred": np.where(right, "goal", "corner"), "confidence": conf,
                        "pred2": "goal", "confidence2": 0.1})
    old = choose_policy(val, hedge_rule="cumulative")
    new = choose_policy(val, hedge_rule="local", key_acc=0.9, two_options=True)
    assert old["hedge"] < 0.2 < 0.4 < new["hedge"] < 0.6
    assert new["plain_key"] >= new["plain"]
    assert new["two"] is not None


def test_cross_fit_chooses_cut_offs_without_the_scored_matches(monkeypatch):
    import commentary_error_eval as m
    seen = []

    def fake_policy(fit, **kwargs):
        seen.append(set(fit.game))
        return POLICY

    monkeypatch.setattr(m, "choose_policy", fake_policy)
    pred = frame([(42, g, 1, "01-00.000", "goal", "goal", 0.9) for g in range(1, 7)])
    scored = cross_fit(pred, to_lines(pred), {}, folds=2)
    assert len(scored) == 6
    for fit_games in seen:
        scored_games = set(range(1, 7)) - fit_games
        assert fit_games and scored_games and not fit_games & scored_games
