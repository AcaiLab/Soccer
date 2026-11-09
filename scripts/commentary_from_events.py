"""Generate three-audience commentary for a match from the classifier's predictions.

What goes in, per event:
  - the event type: the classifier's prediction (`pred` column of
    sequence_test_predictions.csv). The ground-truth `label` column is never read.
  - the event time: the `event_tag` the classifier was run on. This is still the
    annotated event time -- the classifier labels a window around a known moment
    and does not find events by itself, so this is not yet live commentary.
  - pre-match facts only: team names, venue, appointed referee. Nothing from the
    match's human-written commentary, and not the final score.
  - with --val-predictions, how sure the model is: each event is said plainly,
    hedged ("it looks like ..."), or replaced by a neutral line, by its confidence.
    The two thresholds are picked on validation predictions only: the lowest
    confidence at which validation accuracy still reaches --confident-acc / --hedge-acc.

Only test-split games are valid inputs: the classifier never trained on them.

Usage:
    python scripts/commentary_from_events.py \
        --predictions <run>/results_f1/robustness/epl1720/sequence/sequence_test_predictions.csv \
        --game 286 177 --seed 42 --out commentary_demo         --val-predictions <same run>/sequence_val_predictions.csv   # optional: hedge by confidence
"""

from __future__ import annotations

import argparse
import csv
import json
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
)
from soccer.config import data_path, load_config, repo_path
from soccer.manifest import load_manifest, normalize_game_id
from soccer.pipeline import annotation_for


def tag_to_seconds(tag: str) -> float:
    minutes, seconds = tag.split("-")
    return int(minutes) * 60 + float(seconds)


def clock(tag: str) -> str:
    s = int(tag_to_seconds(tag))
    return f"{s // 60:02d}:{s % 60:02d}"


def load_predictions(path: pathlib.Path, game: str, seed: int) -> list[dict]:
    """One row per (half, event time), predicted label only, in match order.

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
                         "confidence": float(r["confidence"]) if r.get("confidence") else None})
    rows.sort(key=lambda r: (r["half"], tag_to_seconds(r["event_tag"])))
    return rows


def pick_thresholds(val_predictions: pathlib.Path, seed: int, targets: tuple[float, ...]) -> list[float]:
    """For each target accuracy, the lowest confidence at which validation predictions at or
    above it are still that accurate (inf if none are). Validation only, never test."""
    import pandas as pd
    val = pd.read_csv(val_predictions)
    val = val[val.seed == seed].sort_values("confidence", ascending=False)
    running = (val.label == val.pred).cumsum().to_numpy() / range(1, len(val) + 1)
    out = []
    for target in targets:
        ok = (running >= target).nonzero()[0]
        out.append(float(val.confidence.iloc[ok[-1]]) if len(ok) else float("inf"))
    return out


def tier_of(confidence, thresholds) -> str:
    if thresholds is None or confidence is None:
        return "plain"
    confident, hedged = thresholds
    return "plain" if confidence >= confident else "hedged" if confidence >= hedged else "neutral"


def generate_for_match(cfg: dict, game, predictions: pathlib.Path, seed: int, thresholds=None) -> dict:
    random.seed(seed)
    with open(annotation_for(data_path(cfg, "annotations"), game), encoding="utf-8") as f:
        ctx = pre_match_context(json.load(f))

    events = []
    for row in load_predictions(predictions, game.game_num, seed):
        label = row["pred"]
        tier = tier_of(row["confidence"], thresholds)
        facts = add_referee(EVENT_FACTS.get(label, UNKNOWN_FACTS), label, ctx["referee"])
        if tier == "neutral":
            text = dict.fromkeys(("beginner", "expert", "low_vision"), NEUTRAL_LINE)
        else:
            text = generate_all(hedge(facts) if tier == "hedged" else facts)
        events.append({"half": row["half"], "event_tag": row["event_tag"], "clock": clock(row["event_tag"]),
                       "predicted": label, "confidence": row["confidence"], "tier": tier, **text})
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
                        help="sequence_val_predictions.csv of the same run: enables hedging by confidence")
    parser.add_argument("--confident-acc", type=float, default=0.8,
                        help="validation accuracy required to state an event plainly")
    parser.add_argument("--hedge-acc", type=float, default=0.5,
                        help="validation accuracy required to name an event at all (hedged)")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.manifest:
        cfg["manifest"] = args.manifest
    games = {g.game_num: g for g in load_manifest(repo_path(cfg, "manifest"))}

    thresholds = None
    if args.val_predictions:
        thresholds = pick_thresholds(args.val_predictions, args.seed, (args.confident_acc, args.hedge_acc))
        print(f"Thresholds from validation (seed {args.seed}): plain if confidence >= {thresholds[0]:.3f} "
              f"(val accuracy {args.confident_acc:.0%}), hedged if >= {thresholds[1]:.3f} "
              f"(val accuracy {args.hedge_acc:.0%}), neutral line below")
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "commentary.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for game_id in args.game:
            num = normalize_game_id(game_id)
            if num not in games:
                print(f"  [SKIP] game {num}: not in manifest")
                continue
            match = generate_for_match(cfg, games[num], args.predictions, args.seed, thresholds)
            if not match["events"]:
                print(f"  [SKIP] game {num}: no predictions (not a test-split game?)")
                continue
            md_path = write_markdown(match, out_dir, args.seed)
            tiers = {t: sum(e["tier"] == t for e in match["events"]) for t in ("plain", "hedged", "neutral")}
            print(f"game {num} ({match['home_team']} vs {match['away_team']}): "
                  f"{len(match['events'])} events {tiers} -> {md_path}")
            for ev in match["events"]:
                jf.write(json.dumps({"game_num": num, "match_id": match["match_id"], **ev}, ensure_ascii=False) + "\n")
    print(f"\nAll records also written to {jsonl_path}")


if __name__ == "__main__":
    main()
