"""Static reference data the browser needs once, at load time.

Everything mechanical here is read straight out of `stratego.engine.constants`
so the client can never drift from the engine: piece order, codes, ranks,
inventory counts and the lake mask are derived, not retyped. Only the display
labels and the one-line blurbs are new content, and none of them is consulted
by any rule.

This is also where every opponent gets its plain name, and the card that a
saved game carries about who was played.
"""

from stratego.engine.constants import (
    BLUE,
    EVALUATION_RULES,
    EVALUATION_RULES_V2,
    IMMOVABLE_TYPES,
    LAKE_SQUARES,
    NUM_PIECE_TYPES,
    PIECE_COUNTS,
    PIECE_RANKS,
    PIECE_TYPE_CODES,
    PIECE_TYPE_NAMES,
    PLAYER_NAMES,
    RED,
    RULES_VERSION,
    SETUP_SQUARES,
    TRAINING_RULES,
    IMPLEMENTATION_VERSION,
)
from stratego.engine.coordinates import square_name
from stratego.evaluation.registry import ALL_POLICY_IDS, LADDER_POLICY_IDS, build_policy

from . import WEBAPP_VERSION
from . import versions
from .neural import PHASE9_POLICY_ID, phase9_catalog_entry
from .phase12 import phase12_catalog_entries
from .phase15 import phase15_catalog_entries
from .training_weights import catalog_entries as training_catalog_entries
from .training_weights import is_training_policy_id

#: Abbreviations used on board tiles, where a full name does not fit inside a
#: cell. Display text only; the engine's own `PIECE_TYPE_NAMES` stay canonical.
PIECE_SHORT_NAMES: dict[str, str] = {
    "spy": "Spy",
    "scout": "Scout",
    "miner": "Miner",
    "sergeant": "Sgt",
    "lieutenant": "Lt",
    "captain": "Capt",
    "major": "Maj",
    "colonel": "Col",
    "general": "Gen",
    "marshal": "Marshal",
    "flag": "Flag",
    "bomb": "Bomb",
}

#: Short strategy notes shown in the piece key. Display text only.
PIECE_BLURBS: dict[str, str] = {
    "marshal": "Highest rank. Beats everything except a Bomb, and loses to a Spy that attacks first.",
    "general": "Second-highest rank. Your main attacking piece once the Marshal is known.",
    "colonel": "Strong mid-rank muscle; two of them.",
    "major": "Reliable mid-rank piece; three of them.",
    "captain": "Workhorse rank; four of them.",
    "lieutenant": "Cheap probing rank; four of them.",
    "sergeant": "Lowest ordinary rank above the Scout; four of them.",
    "miner": "The only piece that defuses Bombs. Protect them.",
    "scout": "Moves any distance in a straight line. A long move reveals it to the opponent.",
    "spy": "Beats the Marshal, but only by attacking it. Loses to everything else.",
    "bomb": "Never moves. Destroys any attacker except a Miner.",
    "flag": "Never moves. Lose it and you lose the game.",
}

#: Human-facing names for the terminal reasons the engine can produce.
TERMINAL_LABELS: dict[str, str] = {
    "flag_capture": "Flag captured",
    "opponent_no_legal_move": "One side had no moves left",
    "both_no_legal_move_draw": "Neither side could move - draw",
    "battleless_move_limit_draw": "No-combat move limit reached - draw",
    "absolute_move_limit_draw": "Absolute move limit reached - draw",
    "not_terminal": "In progress",
}

#: Human-facing names for the reveal reasons carried by identity_reveal events.
REVEAL_LABELS: dict[str, str] = {
    "combat": "combat",
    "scout_multisquare": "long Scout move",
    "own_piece": "own piece",
}

#: The rules counted games are played under. Every version meets the same ones,
#: so their scores can be compared, and the Mac mini tests with them too.
STANDARD_RULES = "standard"

RULES_PRESETS = {
    STANDARD_RULES: EVALUATION_RULES_V2,
    "evaluation": EVALUATION_RULES,
    "training": TRAINING_RULES,
}

RULES_LABELS = {
    STANDARD_RULES: "Standard",
    "evaluation": "Old rules, 200-move limit",
    "training": "Old rules, 100-move limit",
}

RULES_NOTES = {
    STANDARD_RULES: (
        "Draw after 200 moves without a fight. A piece can't cross the same line more than "
        "3 turns in a row, and endless chasing isn't allowed. Same for the AI."
    ),
    "evaluation": "Draw after 200 moves without a fight. Shuffling and chasing are allowed.",
    "training": (
        "Draw after 100 moves without a fight. Shuffling and chasing are allowed. "
        "This is what the game used before December 2026."
    ),
}

# ---------------------------------------------------------------------------
# Who the opponents are, in plain words
# ---------------------------------------------------------------------------

#: `id -> (name, description, look-ahead part of the fingerprint)` for the
#: version the game came with, at its three strengths.
CURRENT_RUNGS = {
    versions.CURRENT_ID: (
        versions.CURRENT_NAME,
        "The AI you've been playing since August: the Phase 14 model, looking 4 moves ahead "
        "on 8 guesses at your hidden pieces. Always plays its favorite move.",
        "as current",
    ),
    "phase15_search_maximum": (
        "Current version, longer look-ahead",
        "The same model looking 8 moves ahead on 32 guesses at your hidden pieces. Slower: "
        "up to 5 seconds a move.",
        "strongest",
    ),
    "phase15_p24_direct": (
        "Current version, no look-ahead",
        "The same model playing its first instinct. Fast.",
        None,
    ),
}

BOT_NAMES = {
    "random_legal": ("Random moves", "Plays any legal move."),
    "basic_heuristic": ("Basic bot", "Takes what it can and moves forward."),
    "tactical_rule_based": ("Tactical bot", "Weighs each fight and looks after its flag."),
    "strategic_rule_based": ("Strategic bot", "The toughest bot. Scouts, protects and plans."),
    "stress_scout_rush": ("Scout rush", "Throws its scouts at you."),
    "stress_miner_rush": ("Miner rush", "Goes hunting for bombs."),
    "stress_draw_seeker": ("Draw seeker", "Avoids every fight."),
    "stress_berserker": ("Berserker", "Attacks everything it sees."),
    "stress_information_miser": ("Secret keeper", "Shows you as little as it can."),
    "stress_chaos": ("Chaos", "Changes its mind every move."),
}

#: Section names in the opponent list, in the order they appear.
TIERS = {
    "versions": "AI versions",
    "current": "Current version, other settings",
    "older": "Older models",
    "ladder": "Rule-based bots",
    "stress": "Bots with odd styles",
}


def _piece_entry(piece_type: int) -> dict:
    name = PIECE_TYPE_NAMES[piece_type]
    rank = PIECE_RANKS[piece_type]
    return {
        "type": piece_type,
        "name": name,
        "label": name.capitalize(),
        "short": PIECE_SHORT_NAMES[name],
        # What the tile shows. Combat rank, ascending: Spy 1 through Marshal
        # 10, so a bigger number always beats a smaller one. `PIECE_TYPE_CODES`
        # is the engine's *serialisation* alphabet and runs the other way
        # (Marshal "1", Scout "9"); showing that on a board would invert the
        # reading of every piece, so it stays out of the interface.
        "glyph": PIECE_TYPE_CODES[piece_type] if rank is None else str(rank),
        "rank": rank,
        "count": PIECE_COUNTS[piece_type],
        "movable": piece_type not in IMMOVABLE_TYPES,
        "blurb": PIECE_BLURBS.get(name, ""),
    }


def piece_catalog() -> list[dict]:
    """The 12 piece types in the engine's frozen enumeration order."""
    return [_piece_entry(piece_type) for piece_type in range(NUM_PIECE_TYPES)]


def _bot_entry(policy_id: str) -> dict:
    policy = build_policy(policy_id)
    name, description = BOT_NAMES.get(policy_id, (policy_id, policy.description))
    return {
        "policy_id": policy.policy_id,
        "policy_version": policy.policy_version,
        "label": name,
        "description": description,
        "stochastic": policy.stochastic,
        "tier": "ladder" if policy_id in LADDER_POLICY_IDS else "stress",
    }


def _current_entries() -> list[dict]:
    """The version the game came with, at its three strengths."""
    entries = []
    for entry in phase15_catalog_entries():
        name, description, _look_ahead = CURRENT_RUNGS[entry["policy_id"]]
        main = entry["policy_id"] == versions.CURRENT_ID
        entries.append(dict(
            entry, label=name, description=description, tier="versions" if main else "current"
        ))
    return entries


def _older_entries() -> list[dict]:
    """Models from before the current version, newest first."""
    entries = []
    for entry in reversed(training_catalog_entries()):
        entries.append(dict(entry, label=_snapshot_name(entry["policy_id"]), tier="older"))
    for entry in phase12_catalog_entries():
        entries.append(dict(entry, label=f"Phase 12, {entry['policy_id'].rsplit('_', 1)[-1]}",
                            tier="older"))
    phase9 = phase9_catalog_entry()
    if phase9 is not None:
        entries.append(dict(
            phase9, label="Phase 9", tier="older",
            description="The first self-play version, playing its first instinct.",
        ))
    return entries


def _snapshot_name(policy_id: str) -> str:
    """`training_hour_024` is the Phase 14 model after 24 hours of training."""
    stem = policy_id.removeprefix("training_")
    hour = stem.removeprefix("hour_")
    return f"Phase 14, hour {int(hour)}" if hour.isdigit() else stem


def policy_catalog() -> list[dict]:
    """Every opponent you can pick, in the order the list shows them."""
    dropped = [
        {
            "policy_id": row["policy_id"],
            "policy_version": row["fingerprint"],
            "label": row["name"],
            "description": row["description"],
            "stochastic": False,
            "tier": "versions",
            "state": row["state"],
        }
        for row in versions.FOLDER.list()
        if row["policy_id"] is not None and row["state"] in ("ready", "testing")
    ]
    bots = [_bot_entry(policy_id) for policy_id in ALL_POLICY_IDS]
    entries = dropped + _current_entries() + _older_entries() + bots
    order = list(TIERS)
    return sorted(entries, key=lambda entry: order.index(entry["tier"]))


def opponent_card(policy_id: str, policy_version: str) -> dict:
    """Who is being played. A saved game carries this, and scores are kept per `fingerprint`."""
    if versions.is_version_id(policy_id):
        version = versions.FOLDER.version(policy_id)
        return {
            "id": policy_id,
            "name": version.name,
            "kind": "version",
            "fingerprint": version.fingerprint,
            "series": "exam",
            "games_to_play": version.games_to_play,
            "boards": version.boards,
            "facts": version.facts,
        }
    if policy_id in CURRENT_RUNGS:
        name, _description, look_ahead = CURRENT_RUNGS[policy_id]
        return {
            "id": policy_id,
            "name": name,
            "kind": "version",
            "fingerprint": versions.current_fingerprint(look_ahead),
            "series": "starting line",
            "games_to_play": versions.STARTING_LINE_GAMES,
            "boards": "library",
            "facts": versions.current_facts(),
        }
    older = is_training_policy_id(policy_id) or policy_id == PHASE9_POLICY_ID \
        or policy_id.startswith("phase12_")
    if older:
        name = "Phase 9" if policy_id == PHASE9_POLICY_ID else _snapshot_name(policy_id)
        return {
            "id": policy_id,
            "name": name,
            "kind": "older model",
            "fingerprint": f"{policy_id}@{policy_version}",
            "series": "exam",
            "games_to_play": versions.EXAM_GAMES,
            "boards": "library",
            "facts": {},
        }
    return {
        "id": policy_id,
        "name": BOT_NAMES.get(policy_id, (policy_id,))[0],
        "kind": "bot",
        "fingerprint": f"{policy_id}@{policy_version}",
        "series": None,
        "games_to_play": None,
        "boards": "library",
        "facts": {},
    }


def rules_catalog() -> list[dict]:
    return [
        {
            "key": key,
            "label": RULES_LABELS[key],
            "note": RULES_NOTES[key],
            "battleless_move_limit": rules.battleless_move_limit,
            "absolute_move_limit": rules.absolute_move_limit,
            "context": rules.context,
        }
        for key, rules in RULES_PRESETS.items()
    ]


def board_catalog() -> dict:
    return {
        "rows": 10,
        "columns": 10,
        "lake_squares": list(LAKE_SQUARES),
        "square_names": [square_name(square) for square in range(100)],
        "setup_squares": {
            PLAYER_NAMES[player]: list(SETUP_SQUARES[player]) for player in (RED, BLUE)
        },
    }


def meta_document() -> dict:
    """One payload with everything the client caches at startup."""
    return {
        "webapp_version": WEBAPP_VERSION,
        "rules_version": RULES_VERSION,
        "engine_version": IMPLEMENTATION_VERSION,
        "board": board_catalog(),
        "pieces": piece_catalog(),
        "policies": policy_catalog(),
        "policy_groups": TIERS,
        "rules_presets": rules_catalog(),
        "standard_rules": STANDARD_RULES,
        "terminal_labels": TERMINAL_LABELS,
        "setup_sources": [
            {
                "key": "library",
                "label": "Setup library",
                "detail": "One of 8,000 ready-made setups in 16 styles, sometimes mirrored or "
                          "slightly changed.",
            },
            {
                "key": "bank",
                "label": "Evaluation bank",
                "detail": "Simple setups with the flag in the back rows.",
            },
            {
                "key": "random",
                "label": "Fully random",
                "detail": "Every piece anywhere. Legal, but often a bad setup.",
            },
        ],
    }
