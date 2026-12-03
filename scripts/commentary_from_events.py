"""Generate three-audience commentary for a match from the classifier's predictions.

What goes in, per event:
  - the event type: the classifier's prediction (`pred` column of
    sequence_test_predictions.csv, and its second guess `pred2`). The ground-truth
    `label` column is never read.
  - the event time: the `event_tag` the classifier was run on. This is still the
    annotated event time -- the classifier labels a window around a known moment
    and does not find events by itself, so this is not yet live commentary.
  - pre-match facts only: team names, venue, appointed referee. Nothing from the
    match's human-written commentary, and not the final score.
  - with --val-predictions, how sure the model is. Each event is said in one of four ways:
      plain       stated as fact, if confidence >= the plain cut-off: the lowest confidence at
                  which validation predictions at or above it are still --confident-acc accurate.
                  Goals, cards and penalties need --key-acc instead, since a false one misleads more.
      hedged      "it looks like ...", if the model is still more often right than wrong at that
                  confidence (--hedge-rule local: validation accuracy at that confidence, from an
                  isotonic fit, reaches --hedge-acc).
      two options "it looks like A, or possibly B", with --two-options, if the top two guesses
                  together are still more often right than wrong.
      neutral     "Play continues; it is not clear what just happened." otherwise.
    All cut-offs come from validation predictions only. The referee is named only on plain
    lines, so an uncertain decision is never pinned on a real person.

Only test-split games are valid inputs: the classifier never trained on them.

Usage:
    python scripts/commentary_from_events.py \
        --predictions <run>/sequence_test_predictions.csv --game 286 177 --seed 42 --out commentary_demo \
        --val-predictions <same run>/sequence_val_predictions.csv   # optional: wording by confidence
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random

from soccer.commentary import (
    EVENT_FACTS,
    NEUTRAL_LINE,
    UNKNOWN_FACTS,
    add_referee,
    generate_all,
    hedge,
    pre_match_context,
    two_option_line,
)
from soccer.config import data_path, load_config, repo_path
from soccer.manifest import load_manifest, normalize_game_id
from soccer.pipeline import annotation_for

# Events that change the score or the discipline record, or award a penalty.
KEY_EVENTS = ("goal", "penalty", "foul_lead_to_penalty", "red_card", "yellow_card")


def tag_to_seconds(tag: str) -> float:
    minutes, seconds = tag.split("-")
    return int(minutes) * 60 + float(seconds)


def clock(tag: str) -> str:
    s = int(tag_to_seconds(tag))
    return f"{s // 60:02d}:{s % 60:02d}"


def _float(value):
    return float(value) if value not in (None, "") else None


def load_predictions(path: pathlib.Path, game: str, seed: int) -> list[dict]:
    """One row per (half, event time), predicted labels only, in match order.

    Events that share a timestamp got identical input, so they got the same
    prediction; they are collapsed into one line of commentary.
    """
    seen, rows = set(), []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["game"] != game or int(r["seed"]) != seed:
                continue
            key = (int(r["half"]), r["event_tag"])
            if key in seen:
                continue
            seen.add(key)
            rows.append({"half": key[0], "event_tag": key[1], "pred": r["pred"],
                         "confidence": _float(r.get("confidence")),
                         "pred2": r.get("pred2") or None, "confidence2": _float(r.get("confidence2"))})
    rows.sort(key=lambda r: (r["half"], tag_to_seconds(r["event_tag"])))
    return rows


def thresholds_from_frame(val, targets: tuple[float, ...]) -> list[float]:
    """For each target accuracy, the lowest confidence at which validation predictions at or
    above it are still that accurate (inf if none are). Validation only, never test."""
    val = val.sort_values("confidence", ascending=False)
    running = (val.label == val.pred).cumsum().to_numpy() / range(1, len(val) + 1)
    out = []
    for target in targets:
        ok = (running >= target).nonzero()[0]
        out.append(float(val.confidence.iloc[ok[-1]]) if len(ok) else float("inf"))
    return out


def local_cutoff(score, correct, target: float) -> float:
    """The lowest score at which accuracy *at that score* (an isotonic fit of correct on score)
    reaches target; inf if it never does. Unlike thresholds_from_frame, which averages over
    everything above a cut-off, this stops at the point where the model is wrong more often
    than right."""
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(score, correct)
    ok = score[fit.predict(score) >= target]
    return float(ok.min()) if len(ok) else float("inf")


def choose_policy(val, confident_acc=0.8, hedge_acc=0.5, hedge_rule="local", key_acc=None,
                  two_options=False, referee_on=("plain",)) -> dict:
    """All cut-offs for one seed's validation predictions (rows with label, pred, confidence,
    and pred2/confidence2 for two options)."""
    plain, cumulative_hedge = thresholds_from_frame(val, (confident_acc, hedge_acc))
    hedge_cut = cumulative_hedge if hedge_rule == "cumulative" else \
        local_cutoff(val.confidence, val.label == val.pred, hedge_acc)
    policy = {"plain": plain, "hedge": hedge_cut, "plain_key": None, "two": None, "referee_on": tuple(referee_on)}
    if key_acc is not None:
        key = val[val.pred.isin(KEY_EVENTS)]
        policy["plain_key"] = max(plain, thresholds_from_frame(key, (key_acc,))[0])
    if two_options:
        both = val.dropna(subset=["pred2", "confidence2"])
        policy["two"] = local_cutoff(both.confidence + both.confidence2,
                                     (both.label == both.pred) | (both.label == both.pred2), hedge_acc)
    return policy


def tier_for(pred, confidence, confidence2, policy) -> str:
    """plain / hedged / two_options / neutral for one prediction under a policy (None: always plain)."""
    if policy is None or confidence is None:
        return "plain"
    plain = policy["plain_key"] if policy.get("plain_key") is not None and pred in KEY_EVENTS else policy["plain"]
    if confidence >= plain:
        return "plain"
    if confidence >= policy["hedge"]:
        return "hedged"
    if policy.get("two") is not None and confidence2 is not None and not math.isnan(confidence2) \
            and confidence + confidence2 >= policy["two"]:
        return "two_options"
    return "neutral"


def line_text(label, label2, tier, referee, referee_on=("plain",)) -> dict:
    """The three audience versions of one line."""
    def facts(lab):
        base = EVENT_FACTS.get(lab, UNKNOWN_FACTS)
        return add_referee(base, lab, referee) if tier in referee_on else base

    if tier == "neutral":
        return dict.fromkeys(("beginner", "expert", "low_vision"), NEUTRAL_LINE)
    if tier == "two_options":
        return two_option_line(facts(label), facts(label2))
    return generate_all(hedge(facts(label)) if tier == "hedged" else facts(label))


def generate_for_match(cfg: dict, game, predictions: pathlib.Path, seed: int, policy=None) -> dict:
    random.seed(seed)
    with open(annotation_for(data_path(cfg, "annotations"), game), encoding="utf-8") as f:
        ctx = pre_match_context(json.load(f))
    referee_on = policy["referee_on"] if policy else ("plain",)

    events = []
    for row in load_predictions(predictions, game.game_num, seed):
        tier = tier_for(row["pred"], row["confidence"], row["confidence2"], policy)
        text = line_text(row["pred"], row["pred2"], tier, ctx["referee"], referee_on)
        events.append({"half": row["half"], "event_tag": row["event_tag"], "clock": clock(row["event_tag"]),
                       "predicted": row["pred"], "confidence": row["confidence"],
                       "predicted2": row["pred2"], "confidence2": row["confidence2"], "tier": tier, **text})
    return {"game_num": game.game_num, "match_id": game.match_id, **ctx, "events": events}


def write_markdown(match: dict, out_dir: pathlib.Path, seed: int) -> pathlib.Path:
    lines = [f"# {match['home_team']} vs {match['away_team']} (game {match['game_num']})", "",
             f"Referee: {match['referee']}. Venue: {match['venue']}.", "",
             f"Commentary generated from the BiLSTM classifier's predictions (seed {seed}), "
             f"{len(match['events'])} events. Event types are the model's guesses and can be wrong. "
             f"No player names and no score: the model does not produce either. Event times are the "
             f"annotated times, so this is not live.", ""]
    for ev in match["events"]:
        conf = "" if ev["confidence"] is None else f" ({ev['confidence']:.0%} sure, {ev['tier']})"
        lines += [f"## Half {ev['half']}, {ev['clock']} -- predicted: {ev['predicted']}{conf}",
                  f"- **Beginner:** {ev['beginner']}",
                  f"- **Expert:** {ev['expert']}",
                  f"- **Low vision:** {ev['low_vision']}", ""]
    path = out_dir / f"game_{match['game_num']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, type=pathlib.Path,
                        help="sequence_test_predictions.csv from a sequence_classifier.py run")
    parser.add_argument("--game", nargs="+", required=True, help="Test-split game number(s)")
    parser.add_argument("--seed", type=int, default=42, help="Which training seed's predictions to use")
    parser.add_argument("--manifest", default=None, help="Override $SOCCER_MANIFEST / configs/games.csv")
    parser.add_argument("--out", default="commentary_demo", help="Output directory")
    parser.add_argument("--val-predictions", type=pathlib.Path, default=None,
                        help="sequence_val_predictions.csv of the same run: enables wording by confidence")
    parser.add_argument("--confident-acc", type=float, default=0.8,
                        help="validation accuracy required to state an event plainly")
    parser.add_argument("--key-acc", type=float, default=0.9,
                        help="validation accuracy required to state a goal, card or penalty plainly (0: same as others)")
    parser.add_argument("--hedge-acc", type=float, default=0.5,
                        help="validation accuracy required to name an event at all (hedged)")
    parser.add_argument("--hedge-rule", choices=("local", "cumulative"), default="local",
                        help="local: accuracy at that confidence; cumulative: average over all above it (old rule)")
    parser.add_argument("--two-options", action=argparse.BooleanOptionalAction, default=False,
                        help="name the top two guesses when neither alone is likely enough")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.manifest:
        cfg["manifest"] = args.manifest
    games = {g.game_num: g for g in load_manifest(repo_path(cfg, "manifest"))}

    policy = None
    if args.val_predictions:
        import pandas as pd
        val = pd.read_csv(args.val_predictions)
        policy = choose_policy(val[val.seed == args.seed], args.confident_acc, args.hedge_acc, args.hedge_rule,
                               args.key_acc or None, args.two_options)
        print(f"Cut-offs from validation (seed {args.seed}): {policy}")
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "commentary.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for game_id in args.game:
            num = normalize_game_id(game_id)
            if num not in games:
                print(f"  [SKIP] game {num}: not in manifest")
                continue
            match = generate_for_match(cfg, games[num], args.predictions, args.seed, policy)
            if not match["events"]:
                print(f"  [SKIP] game {num}: no predictions (not a test-split game?)")
                continue
            md_path = write_markdown(match, out_dir, args.seed)
            tiers = {t: sum(e["tier"] == t for e in match["events"])
                     for t in ("plain", "hedged", "two_options", "neutral")}
            print(f"game {num} ({match['home_team']} vs {match['away_team']}): "
                  f"{len(match['events'])} events {tiers} -> {md_path}")
            for ev in match["events"]:
                jf.write(json.dumps({"game_num": num, "match_id": match["match_id"], **ev}, ensure_ascii=False) + "\n")
    print(f"\nAll records also written to {jsonl_path}")


if __name__ == "__main__":
    main()
