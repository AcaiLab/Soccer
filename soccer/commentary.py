"""Audience-adaptive commentary templates: facts and paraphrase pools for every
label the classifier can predict.

Extracted from `scripts/generate_commentary.py` (Sept 28, reviewed against
54,669 real records in `commentary_review_notes.md`) so the same reviewed
templates can be driven by our own event lists instead of that script's
external shard files (`windows.jsonl` / `basic_visual_cues.jsonl`), which are
not part of this repo and are now half-inaccessible.

The fact text and paraphrase pools are unchanged from the reviewed version.
The original's entity injection (player names regex-matched out of the match's
human commentary, plus the final score on every event) was removed: both read
the answer key, so neither can be used when the event comes from the classifier.
"""

from __future__ import annotations

import random

# ---------------------------------------------------------------------------
# FACT DICTIONARIES — one per event type, covering every kept label
# ---------------------------------------------------------------------------
EVENT_FACTS = {
    "goal": {
        "plain_event": "a goal has been scored",
        "rule_context": "the ball has crossed the goal line and the score changes",
        "next_state": "play will restart from the center circle",
        "tactical_context": "the goal alters the match dynamic and forces the conceding team to push forward",
        "visual_state": "players celebrate or react as the ball enters the net",
    },
    "corner": {
        "plain_event": "the attacking team has won a corner",
        "rule_context": "the ball went out over the goal line after touching a defender",
        "next_state": "play restarts from the corner flag",
        "tactical_context": "this becomes a set-piece chance with runners attacking the box",
        "visual_state": "players gather in the penalty area while the taker moves toward the corner flag",
    },
    "foul_with_no_card": {
        "plain_event": "the referee has called a foul",
        "rule_context": "play stops because of illegal contact or a challenge",
        "next_state": "the other team gets a free kick",
        "tactical_context": "the foul breaks the rhythm of the attack or stops a transition",
        "visual_state": "players slow down as the referee signals the direction of the restart",
    },
    "yellow_card": {
        "plain_event": "the referee has shown a yellow card",
        "rule_context": "a yellow card is an official warning to a player",
        "next_state": "the booked player must be careful for the rest of the match",
        "tactical_context": "the caution can change how aggressively that player challenges",
        "visual_state": "the referee holds the yellow card above their head near the offending player",
    },
    "red_card": {
        "plain_event": "a player has been shown a red card",
        "rule_context": "a red card means the player must leave the pitch immediately and the team plays with one fewer player",
        "next_state": "the team is reduced to fewer players for the remainder of the match",
        "tactical_context": "the dismissal forces a complete tactical reorganization, usually with a more defensive shape",
        "visual_state": "the referee holds up the red card while the player leaves the field",
    },
    "second_yellow_card": {
        "plain_event": "a player has received a second yellow card",
        "rule_context": "two yellow cards in the same match result in a red card and an automatic sending off",
        "next_state": "the player must leave the pitch and the team plays short-handed",
        "tactical_context": "the team must reorganize with one fewer player, often sacrificing an attacker for defensive cover",
        "visual_state": "the referee shows the second yellow followed by a red card",
    },
    "off_side": {
        "plain_event": "the attacking player has been called offside",
        "rule_context": "the attacker was ahead of the allowed position when the pass was played",
        "next_state": "the defending team gets the restart",
        "tactical_context": "the offside call nullifies the attacking move and relieves defensive pressure",
        "visual_state": "the assistant referee raises the flag to signal the offside position",
    },
    "saved_by_goal-keeper": {
        "plain_event": "the goalkeeper has made a save",
        "rule_context": "the shot was on target but did not become a goal",
        "next_state": "the ball may stay in play, go out for a corner, or be held by the goalkeeper",
        "tactical_context": "the attack creates a real chance but the keeper prevents the finish",
        "visual_state": "the goalkeeper moves toward the ball and stops it near the goal area",
    },
    "shot_off_target": {
        "plain_event": "a shot has missed the goal",
        "rule_context": "the attempt does not force the goalkeeper to make a save",
        "next_state": "play usually restarts with a goal kick if no defender touched it last",
        "tactical_context": "the chance ends without testing the goalkeeper, often from pressure or a difficult angle",
        "visual_state": "the ball travels wide or over the goal and players begin to reset",
    },
    "substitution": {
        "plain_event": "a substitution is being made",
        "rule_context": "one player leaves and a teammate enters",
        "next_state": "the team may be changing energy, roles, or tactics",
        "tactical_context": "the change may alter the shape, pressing, or attacking outlet",
        "visual_state": "activity shifts to the sideline as one player comes off and another prepares to enter",
    },
    "free_kick": {
        "plain_event": "a free kick has been awarded",
        "rule_context": "the fouled team gets an uncontested kick from the spot of the foul",
        "next_state": "play restarts once the ball is placed and the wall is set",
        "tactical_context": "depending on the location, this could be a direct shooting chance or a build-up opportunity",
        "visual_state": "the attacking team lines up while defenders form a wall",
    },
    "penalty": {
        "plain_event": "a penalty kick has been awarded",
        "rule_context": "a foul was committed inside the penalty area, giving the attacking team a direct shot from the spot",
        "next_state": "all other players must stay outside the box until the kick is taken",
        "tactical_context": "penalties are converted roughly 75-80% of the time, making this a high-probability scoring chance",
        "visual_state": "the penalty taker places the ball on the spot while the goalkeeper stands on the line",
    },
    "clearance": {
        "plain_event": "a defender has cleared the ball",
        "rule_context": "the defending player kicks the ball away from their goal area to relieve pressure",
        "next_state": "the ball goes upfield and both teams contest for possession",
        "tactical_context": "the clearance breaks the attacking momentum and gives the defense time to reorganize",
        "visual_state": "a defender strikes the ball away from the danger zone, often under pressure",
    },
    "lead_to_corner": {
        "plain_event": "the ball has been deflected out for a corner",
        "rule_context": "a defending player touched the ball last before it crossed the goal line",
        "next_state": "the attacking team will take a corner kick",
        "tactical_context": "the deflection prevents an immediate chance but concedes a set-piece opportunity",
        "visual_state": "the ball deflects off a defender and crosses the goal line near the corner flag",
    },
    "ball_possession": {
        "plain_event": "a team is controlling possession",
        "rule_context": "the team with the ball is passing and retaining it without losing control",
        "next_state": "the attacking team looks for an opening or builds up play",
        "tactical_context": "sustained possession pins the opposition back and creates space for movement",
        "visual_state": "players pass the ball among themselves while the opposition tries to press and win it back",
    },
    "ball_out_of_play": {
        "plain_event": "the ball has gone out of play",
        "rule_context": "the ball crossed the touchline or goal line and play is temporarily stopped",
        "next_state": "play restarts with a throw-in, goal kick, or corner depending on which team touched it last",
        "tactical_context": "the stoppage gives both teams a moment to reposition",
        "visual_state": "the ball crosses the boundary line and a player retrieves it for the restart",
    },
    "throw_in": {
        "plain_event": "a throw-in has been awarded",
        "rule_context": "the ball crossed the touchline and the team that did not touch it last gets to throw it in",
        "next_state": "the player must throw the ball with both hands from behind their head",
        "tactical_context": "a throw-in near the opponent's box can become a dangerous attacking set piece",
        "visual_state": "a player holds the ball at the sideline and throws it to a teammate",
    },
    "injury": {
        "plain_event": "play has stopped for an injury",
        "rule_context": "the referee stops play when a player appears to be seriously hurt",
        "next_state": "medical staff come onto the pitch to assess the player",
        "tactical_context": "the stoppage breaks the flow of the game and may lead to a substitution",
        "visual_state": "a player is on the ground receiving treatment while teammates and opponents wait",
    },
    "foul_lead_to_penalty": {
        "plain_event": "a foul inside the penalty area has been called",
        "rule_context": "the defending player committed an illegal challenge inside their own box",
        "next_state": "a penalty kick will be awarded to the attacking team",
        "tactical_context": "this is a critical error by the defense, giving the opponent a high-probability scoring chance",
        "visual_state": "the referee points to the penalty spot after the foul in the box",
    },
    "var": {
        "plain_event": "the video assistant referee is reviewing a decision",
        "rule_context": "VAR checks are used for goals, penalties, red cards, and mistaken identity",
        "next_state": "the on-field referee may go to the monitor or accept the VAR recommendation",
        "tactical_context": "the review pause creates uncertainty and can reverse a key moment in the match",
        "visual_state": "play is paused while the referee signals the VAR check with a rectangle gesture",
    },
    "start_of_half_game": {
        "plain_event": "the half is about to begin",
        "rule_context": "the referee blows the whistle to start play from the center circle",
        "next_state": "one team kicks off and the match is underway",
        "tactical_context": "teams begin in their planned formation and tactical setup",
        "visual_state": "players take their positions across the pitch as the referee prepares to start",
    },
    "end_of_half_game": {
        "plain_event": "the referee has blown the whistle to end this half",
        "rule_context": "no more play will happen in this half",
        "next_state": "the players leave the pitch for the break or the match is over",
        "tactical_context": "the manager will use the interval to make tactical adjustments",
        "visual_state": "players walk off the pitch toward the tunnel or shake hands",
    },
}

UNKNOWN_FACTS = {
    "plain_event": "an event has occurred",
    "rule_context": "the specific event type could not be determined",
    "next_state": "play continues",
    "tactical_context": "the flow of the game continues",
    "visual_state": "the broadcast continues showing the match action",
}

# ---------------------------------------------------------------------------
# PARAPHRASE POOLS — surface variation for each audience
# ---------------------------------------------------------------------------
BEGINNER_OPENERS = [
    "{event}.", "Here, {event}.", "In this moment, {event}.",
    "What just happened is that {event}.", "Right now, {event}.",
    "At this point, {event}.", "We can see that {event}.",
]
BEGINNER_BRIDGES = [
    "In simple terms, {context}.", "What this means is that {context}.",
    "Basically, {context}.", "To explain, {context}.",
    "This means {context}.", "Put simply, {context}.",
]
BEGINNER_CLOSERS = [
    "The next thing to watch is that {next}.", "What happens next: {next}.",
    "Now, {next}.", "From here, {next}.", "Going forward, {next}.",
    "Keep an eye out — {next}.",
]
EXPERT_OPENERS = [
    "{event}.", "Key moment — {event}.", "The decisive action: {event}.",
    "Tactically significant — {event}.", "{event}, a pivotal moment.",
]
EXPERT_BRIDGES = [
    "Tactically, {context}.", "The implication: {context}.",
    "From a tactical standpoint, {context}.", "This matters because {context}.",
    "Strategically, {context}.",
]
EXPERT_CLOSERS = [
    "The immediate consequence: {next}.", "What follows — {next}.",
    "This sets up a situation where {next}.", "Next, {next}.",
    "The knock-on effect: {next}.",
]
LOW_VISION_OPENERS = [
    "{event}.", "What's happening: {event}.", "Right now, {event}.",
    "On your screen, {event}.",
]
LOW_VISION_VISUAL = [
    "The broadcast shows {visual}.", "Visually, {visual}.",
    "On screen, {visual}.", "The camera shows {visual}.",
]
LOW_VISION_CLOSERS = [
    "The important change is that {next}.", "What to listen for next: {next}.",
    "Coming up, {next}.", "Next, {next}.",
]


# ---------------------------------------------------------------------------
# Pre-match context: only what is public before kickoff (team names, venue,
# appointed referee). Nothing from the match's human commentary, and not the
# final score, is used anywhere in this module.
# ---------------------------------------------------------------------------
# How each decision names the (pre-match appointed) referee. {ref} is the name.
REFEREE_WORDING = {
    "foul_with_no_card": "referee {ref} has called a foul",
    "yellow_card": "referee {ref} has shown a yellow card",
    "red_card": "referee {ref} has shown a red card",
    "second_yellow_card": "referee {ref} has shown a second yellow card",
    "penalty": "referee {ref} has awarded a penalty kick",
    "foul_lead_to_penalty": "referee {ref} has called a foul inside the penalty area",
}


def pre_match_context(raw_json: dict) -> dict:
    mi = raw_json.get("match_info", {})
    ref = raw_json.get("referee_data", {})
    return {
        "home_team": mi.get("home_team", ""),
        "away_team": mi.get("away_team", ""),
        "venue": mi.get("venue", ""),
        "referee": ref.get("detected_name", ""),
    }


def add_referee(facts: dict, label: str, referee: str) -> dict:
    """Name the (pre-match appointed) referee on decisions they make."""
    if not referee or label not in REFEREE_WORDING:
        return facts
    return {**facts, "plain_event": REFEREE_WORDING[label].format(ref=referee)}



def hedge(facts: dict) -> dict:
    """The same facts, worded as a likely rather than a certain event."""
    return {**facts, "plain_event": "it looks like " + facts["plain_event"]}


# Said when the classifier is too unsure to name the event at all.
NEUTRAL_LINE = "Play continues; it is not clear what just happened."


def two_option_line(first: dict, second: dict) -> dict[str, str]:
    """When the model is torn between two events: name both as possibilities and claim nothing
    else (no rule explanation or consequence, since those would belong to one of the two)."""
    a, b = _fix_article(first["plain_event"]), _fix_article(second["plain_event"])
    return dict.fromkeys(("beginner", "expert", "low_vision"), f"It looks like {a}, or possibly {b}.")

# ---------------------------------------------------------------------------
# Grammar helpers
# ---------------------------------------------------------------------------
def a_or_an(word: str) -> str:
    if not word:
        return "a"
    return "an" if word[0].lower() in "aeiou" else "a"


def format_label(label: str) -> str:
    return label.replace("_", " ").replace("-", " ")


# ---------------------------------------------------------------------------
# Commentary generation
# ---------------------------------------------------------------------------
def opening(templates: list[str], event: str) -> str:
    text = random.choice(templates).format(event=event)
    return text[0].upper() + text[1:]


def _fix_article(event: str) -> str:
    if event.startswith("a ") and event[2:3] in "aeiou":
        return "an " + event[2:]
    return event


def generate_beginner(facts: dict) -> str:
    event = _fix_article(facts["plain_event"])
    opener = opening(BEGINNER_OPENERS, event)
    bridge = random.choice(BEGINNER_BRIDGES).format(context=facts["rule_context"])
    closer = random.choice(BEGINNER_CLOSERS).format(next=facts["next_state"])
    return f"{opener} {bridge} {closer}"


def generate_expert(facts: dict) -> str:
    event = _fix_article(facts["plain_event"])
    opener = opening(EXPERT_OPENERS, event)
    bridge = random.choice(EXPERT_BRIDGES).format(context=facts["tactical_context"])
    closer = random.choice(EXPERT_CLOSERS).format(next=facts["next_state"])
    return f"{opener} {bridge} {closer}"


def generate_low_vision(facts: dict) -> str:
    event = _fix_article(facts["plain_event"])
    opener = opening(LOW_VISION_OPENERS, event)
    visual = random.choice(LOW_VISION_VISUAL).format(visual=facts["visual_state"])
    closer = random.choice(LOW_VISION_CLOSERS).format(next=facts["next_state"])
    return f"{opener} {visual} {closer}"


def generate_all(facts: dict) -> dict[str, str]:
    """All three audience variants for one event's facts."""
    return {
        "beginner": generate_beginner(facts),
        "expert": generate_expert(facts),
        "low_vision": generate_low_vision(facts),
    }
