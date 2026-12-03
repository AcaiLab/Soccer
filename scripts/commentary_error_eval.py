"""How often does the generated commentary say something wrong or misleading?

The commentary (scripts/commentary_from_events.py) turns each predicted event into a line
from a fixed template, so a line's claim is exactly "event X happened" (or "X, or possibly
Y"). Depending on the classifier's confidence it is said plainly, hedged ("it looks like"),
as two options, or replaced by a neutral line. All three audience versions (beginner,
expert, low vision) make the same claim, so the claim can be scored exactly against the
annotation, without generating or reading text.

One line per (match, half, event time); a time with two annotated events counts as
correct if the claim matches either.

Measures, per seed, then mean and sd over seeds:
  misleading      -- a wrong event stated plainly (share of all lines)
  wrong, hedged   -- a wrong event, flagged as uncertain (one guess or two)
  silent          -- the neutral line (nothing false, but nothing said)
  severity        -- for wrong claims: a false goal / card / penalty, a real one reported as
                     something routine, a mix-up within one incident (corner vs lead to corner),
                     or a mix-up between routine events
  false referee   -- a wrong card / foul / penalty decision attributed to the named referee
  key events      -- for every real goal, card and penalty: was it said plainly, hedged,
                     as one of two options, left unsaid, or described as something else?

Wording rules compared (each adds one change to the one before):
  before        -- the rules of the Week 9 demo: hedge whenever the average accuracy of
                   everything above the confidence is at least 50%; referee named when hedged
  silence       -- hedge only where accuracy *at* that confidence is at least 50%, otherwise
                   say nothing; referee named on plain lines only
  two_options   -- + "A, or possibly B" where the top two guesses together are likely enough
  key_bar       -- + goals, cards and penalties stated plainly only at 90% validation accuracy

The cut-offs are chosen on validation, so measuring them on the same validation events
would be circular. On validation they are cross-fitted: chosen on half the matches,
measured on the other half, and swapped. On test (--test-predictions, with --final naming
the rule set picked on validation) they are chosen on all of validation and applied once.

Usage:
    python scripts/commentary_error_eval.py --val-predictions <run>/sequence_val_predictions.csv --out <dir>
    python scripts/commentary_error_eval.py --val-predictions ... --test-predictions <run>/sequence_test_predictions.csv \
        --final key_bar --out <dir>
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from commentary_from_events import KEY_EVENTS, choose_policy, tier_for

from soccer.commentary import REFEREE_WORDING

# Pairs that are two views of the same incident: mixing them up is a small error.
SAME_INCIDENT = ({"corner", "lead_to_corner"}, {"penalty", "foul_lead_to_penalty"},
                 {"foul_with_no_card", "free_kick"})
SEVERITIES = ("false_key_event", "missed_key_event", "same_incident", "routine_mixup")
TIERS = ("plain", "hedged", "two_options", "neutral")
POLICIES = {
    "before": {"hedge_rule": "cumulative", "referee_on": ("plain", "hedged")},
    "silence": {"hedge_rule": "local"},
    "two_options": {"hedge_rule": "local", "two_options": True},
    "key_bar": {"hedge_rule": "local", "two_options": True, "key_acc": 0.9},
}


def to_lines(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, game, half, event time): the claim(s), confidences, and the true labels.

    Events at the same time got the same input and so the same prediction (as in
    commentary_from_events.load_predictions); they become one line of commentary.
    """
    keys = ["seed", "game", "half", "event_tag"]
    cols = [c for c in ("pred", "confidence", "pred2", "confidence2") if c in pred]
    first = pred.groupby(keys, sort=False)[cols].first()
    truth = pred.groupby(keys, sort=False)["label"].agg(frozenset).rename("truth")
    out = first.join(truth).reset_index()
    for c in ("pred2", "confidence2"):
        if c not in out:
            out[c] = None
    return out


def severity(claim: str, truth: frozenset) -> str:
    """How bad a wrong claim is. Only call for claims not in `truth`."""
    if any(claim in pair and truth & pair for pair in SAME_INCIDENT):
        return "same_incident"
    if claim in KEY_EVENTS:
        return "false_key_event"
    if truth & set(KEY_EVENTS):
        return "missed_key_event"
    return "routine_mixup"


def score_lines(lines: pd.DataFrame, policy) -> pd.DataFrame:
    out = lines.copy()
    out["tier"] = [tier_for(p, c, c2, policy)
                   for p, c, c2 in zip(out.pred, out.confidence, out.confidence2, strict=True)]
    two = out.tier == "two_options"
    out["correct"] = [p in t or (tw and p2 in t)
                      for p, p2, t, tw in zip(out.pred, out.pred2, out.truth, two, strict=True)]
    out["severity"] = [None if ok else severity(p, t)
                       for p, t, ok in zip(out.pred, out.truth, out.correct, strict=True)]
    referee_on = policy["referee_on"] if policy else ("plain",)
    out["false_referee"] = [(not ok) and tier in referee_on and
                            (p in REFEREE_WORDING or (tier == "two_options" and p2 in REFEREE_WORDING))
                            for p, p2, tier, ok in zip(out.pred, out.pred2, out.tier, out.correct, strict=True)]
    return out


def folds_of(games, folds: int, rng_seed: int = 0) -> dict:
    games = np.array(sorted(games))
    return dict(zip(np.random.default_rng(rng_seed).permutation(games), np.arange(len(games)) % folds, strict=True))


def cross_fit(val_pred: pd.DataFrame, val_lines: pd.DataFrame, policy_kwargs: dict, folds: int = 2):
    """Score validation lines with cut-offs chosen on the other folds' matches (per seed)."""
    fold_of = folds_of(val_pred.game.unique(), folds)
    parts = []
    for seed, lines in val_lines.groupby("seed"):
        rows = val_pred[val_pred.seed == seed]
        for k in range(folds):
            policy = choose_policy(rows[rows.game.map(fold_of) != k], **policy_kwargs)
            parts.append(score_lines(lines[lines.game.map(fold_of) == k], policy))
    return pd.concat(parts, ignore_index=True)


def summarise(scored: pd.DataFrame) -> dict:
    """Rates per seed, then mean and sd over seeds."""
    per_seed = []
    for _, d in scored.groupby("seed"):
        n = len(d)
        wrong = ~d.correct
        r = {"lines": n}
        for t in TIERS:
            r[t] = (d.tier == t).mean()
        r |= {"misleading": ((d.tier == "plain") & wrong).sum() / n,
              "wrong_hedged": (d.tier.isin(["hedged", "two_options"]) & wrong).sum() / n,
              "wrong_total": (wrong & (d.tier != "neutral")).sum() / n,
              "named_right_single": (d.tier.isin(["plain", "hedged"]) & d.correct).sum() / n,
              "right_in_two_options": ((d.tier == "two_options") & d.correct).sum() / n,
              "silent_but_classifier_right": ((d.tier == "neutral") & (d.pred.combine(d.truth, lambda p, t: p in t))
                                              ).sum() / n,
              "plain_precision": d[d.tier == "plain"].correct.mean(),
              "hedged_precision": d[d.tier == "hedged"].correct.mean(),
              "two_options_precision": d[d.tier == "two_options"].correct.mean(),
              "false_referee": d.false_referee.sum() / n}
        for s in SEVERITIES:
            r[f"misleading_{s}"] = ((d.tier == "plain") & (d.severity == s)).sum() / n
        per_seed.append(r)
    df = pd.DataFrame(per_seed)
    return {k: {"mean": float(df[k].mean()), "sd": float(df[k].std(ddof=1)) if len(df) > 1 else 0.0}
            for k in df.columns}


def key_event_outcomes(scored: pd.DataFrame) -> pd.DataFrame:
    """For each real key event: share said plainly, hedged, as one of two options, left unsaid,
    or described as something else."""
    rows = []
    for ev in KEY_EVENTS:
        d = scored[scored.truth.map(lambda t, ev=ev: ev in t)]
        named = d.pred == ev
        in_two = (d.tier == "two_options") & ((d.pred == ev) | (d.pred2 == ev))
        rows.append({"event": ev, "lines_per_seed": len(d) / scored.seed.nunique(),
                     "said_plainly": ((d.tier == "plain") & named).mean(),
                     "said_hedged": ((d.tier == "hedged") & named).mean(),
                     "one_of_two_options": in_two.mean(),
                     "left_unsaid": (d.tier == "neutral").mean(),
                     "called_something_else": ((d.tier != "neutral") & ~named & ~in_two).mean()})
    return pd.DataFrame(rows)


def claim_precision(scored: pd.DataFrame) -> pd.DataFrame:
    """When the commentary states a key event plainly, how often did it happen?"""
    rows = []
    for ev in KEY_EVENTS:
        d = scored[(scored.tier == "plain") & (scored.pred == ev)]
        rows.append({"claim": ev, "plain_claims_per_seed": len(d) / max(scored.seed.nunique(), 1),
                     "true": d.correct.mean() if len(d) else float("nan"),
                     "top_actual": "" if d.correct.all() else
                     ", ".join(f"{k} {v}" for k, v in d[~d.correct].truth.map(lambda t: "/".join(sorted(t)))
                               .value_counts().head(3).items())})
    return pd.DataFrame(rows)


def tradeoff(val_pred, val_lines, policy_kwargs, confident_targets, folds=2) -> pd.DataFrame:
    rows = []
    for c in confident_targets:
        s = summarise(cross_fit(val_pred, val_lines, {**policy_kwargs, "confident_acc": c}, folds))
        rows.append({"confident_acc": c, **{k: s[k]["mean"] for k in
                                            (*TIERS, "misleading", "wrong_hedged", "wrong_total",
                                             "named_right_single")}})
    return pd.DataFrame(rows)


def write_outputs(out: pathlib.Path, name: str, scored: pd.DataFrame):
    key_event_outcomes(scored).to_csv(out / f"{name}_key_events.csv", index=False, float_format="%.4f")
    claim_precision(scored).to_csv(out / f"{name}_claim_precision.csv", index=False, float_format="%.4f")
    scored.assign(truth=scored.truth.map(lambda t: "/".join(sorted(t)))).to_csv(
        out / f"{name}_lines.csv", index=False, float_format="%.4f")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val-predictions", required=True, type=pathlib.Path)
    parser.add_argument("--test-predictions", type=pathlib.Path, default=None)
    parser.add_argument("--final", choices=list(POLICIES), default=None,
                        help="the rule set chosen on validation; required with --test-predictions")
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    if args.test_predictions and not args.final:
        parser.error("--test-predictions needs --final (the rule set chosen on validation)")
    args.out.mkdir(parents=True, exist_ok=True)

    val_pred = pd.read_csv(args.val_predictions)
    val_lines = to_lines(val_pred)
    results = {"policies": {k: {kk: list(v) if isinstance(v, tuple) else v for kk, v in p.items()}
                            for k, p in POLICIES.items()},
               "same_incident": [sorted(p) for p in SAME_INCIDENT], "key_events": list(KEY_EVENTS)}
    for name, kwargs in POLICIES.items():
        scored = cross_fit(val_pred, val_lines, kwargs, args.folds)
        results[f"val/{name}"] = summarise(scored)
        write_outputs(args.out, f"val_{name}", scored)
    grid = [round(x, 2) for x in np.arange(0.6, 0.96, 0.05)]
    for name in ("before", args.final or "key_bar"):
        tradeoff(val_pred, val_lines, POLICIES[name], grid, args.folds).to_csv(
            args.out / f"val_tradeoff_{name}.csv", index=False, float_format="%.4f")

    if args.test_predictions:
        test_lines = to_lines(pd.read_csv(args.test_predictions))
        for name in ("before", args.final):
            policies = {int(s): choose_policy(val_pred[val_pred.seed == s], **POLICIES[name])
                        for s in sorted(val_pred.seed.unique())}
            scored = pd.concat([score_lines(lines, policies[int(s)]) for s, lines in test_lines.groupby("seed")],
                               ignore_index=True)
            results[f"test/{name}"] = summarise(scored)
            results[f"test_cutoffs/{name}"] = {s: {k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}
                                               for s, p in policies.items()}
            write_outputs(args.out, f"test_{name}", scored)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    shown = (*TIERS, "misleading", "wrong_hedged", "wrong_total", "named_right_single", "right_in_two_options",
             "silent_but_classifier_right", "plain_precision", "hedged_precision", "two_options_precision",
             "false_referee", *(f"misleading_{s}" for s in SEVERITIES))
    names = [k for k in results if "/" in k and not k.startswith("test_cutoffs")]
    print(f"{'':32s}" + "".join(f"{n:>18s}" for n in names))
    for k in shown:
        print(f"{k:32s}" + "".join(f"{results[n][k]['mean']:>11.3f}±{results[n][k]['sd']:.3f}" for n in names))
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
