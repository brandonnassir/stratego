"""Step 1's proof: is the bomb hint gone, and did anything else change?

No AI plays here. Every check replays games that were already saved, from the 3,000 that October's
two_rules test played under the new rules and the 3,000 it played under the old ones, and compares
what an AI would see. 1,000 of each are picked at random, always the same ones.

1. Swaps. Replay each game twice. The second time, pieces the watching player never got to identify
   have traded places: a hidden bomb with a hidden sergeant, the flag with a hidden sergeant, or all
   of them shuffled. What that player sees has to be exactly the same, move by move, until one of the
   swapped pieces moves or is revealed. Some of the games are also checked with the old notes, where
   the check has to find the hint.

2. Same as before. Everything both players see, compared between copies of the game's code: this one,
   this one before the fix, and the laptop game's own copy with its own fix.

  .venv/bin/python scripts/phase19_bomb_fix_proof.py --before COMMIT --laptop COMMIT --out DIR
"""

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMES = Path("/Volumes/Brandon_Washington/stratego_phase19/two_rules/games.jsonl")
KINDS = ("bomb_and_sergeant", "flag_and_sergeant", "all_shuffled")
#: The opponent's pieces in the AI's inputs that carry the "didn't attack" note.
NOTE_INPUTS = {96, 97, 98, 99}


def read_games(rules: str, how_many: int) -> "list[dict]":
    with GAMES.open() as lines:
        games = [game for game in map(json.loads, lines) if game["rules"] == rules]
    games.sort(key=lambda game: game["game_id"])
    return random.Random(19).sample(games, min(how_many, len(games)))


def setups_of(game: dict):
    from stratego.evaluation.phase19.boards import baseline_boards

    global _BOARDS
    try:
        boards = _BOARDS
    except NameError:
        boards = _BOARDS = baseline_boards()
    return boards[game["board"]].engine_setups()


def rules_for(rules: str, notes: str):
    from stratego.engine.constants import EVALUATION_RULES, EVALUATION_RULES_V2

    chosen = {"old": EVALUATION_RULES, "new": EVALUATION_RULES_V2}[rules]
    if notes == "as_is":
        return chosen
    if notes.startswith("laptop_"):
        from webapp2.bomb_fix import FIXED, OLD, rules_with_hint

        return rules_with_hint(chosen, FIXED if notes == "laptop_fair" else OLD)
    return dataclasses.replace(chosen, old_notes=notes == "old")


# -- swaps ---------------------------------------------------------------------


def last_hidden_position(game: dict, red, blue, rules) -> "tuple[dict, dict]":
    """For each piece, how many moves it stays still and unidentified; and who it stood next to."""
    from stratego.engine.coordinates import NEIGHBOURS
    from stratego.engine.state import create_game
    from stratego.engine.transition import apply_action

    state = create_game(red, blue, rules=rules, game_id=game["game_id"])
    hidden_until = {piece.piece_id: len(game["actions"]) for piece in state.pieces}
    #: First move after which the piece had stood next to an enemy on its own side's turn.
    noted_from: "dict[int, int]" = {}
    exposed = set()
    for move, action in enumerate(game["actions"]):
        mover = state.acting_player
        for piece in state.pieces_of(mover):
            if piece.alive and piece.piece_id not in noted_from and any(
                state.board[square] is not None and state.pieces[state.board[square]].owner != mover
                for square in NEIGHBOURS[piece.current_square]
            ):
                noted_from[piece.piece_id] = move + 1
        apply_action(state, action)
        for piece in state.pieces:
            watcher = 1 - piece.owner
            if piece.piece_id not in exposed and (piece.has_moved or piece.known_to(watcher)):
                exposed.add(piece.piece_id)
                hidden_until[piece.piece_id] = move
    return hidden_until, noted_from


def swaps_to_try(watcher: int, red, blue, hidden_until, noted_from, draws) -> "list[dict]":
    """Every trade to test in one game, as {piece that changes: its new type}, and how long to compare."""
    from stratego.engine.constants import BOMB, FLAG, SERGEANT

    first = 40 * (1 - watcher)
    army = (red, blue)[1 - watcher]
    types = {first + place: kind for place, kind in enumerate(army)}
    sergeants = [piece for piece, kind in types.items() if kind == SERGEANT]
    partner = max(sergeants, key=lambda piece: hidden_until[piece])
    whole_game = len_of_game(hidden_until)
    tries = []
    for piece, kind in types.items():
        if kind in (BOMB, FLAG):
            until = min(hidden_until[piece], hidden_until[partner])
            tries.append({
                "kind": "bomb_and_sergeant" if kind == BOMB else "flag_and_sergeant",
                "changes": {piece: SERGEANT, partner: kind},
                "until": until,
                # The hint only shows once one of the two stood next to an enemy, and nobody
                # looks at the board after the last move.
                "could_show": min(noted_from.get(piece, 10**9), noted_from.get(partner, 10**9))
                <= min(until, whole_game - 1),
            })
    still = [piece for piece in types if hidden_until[piece] >= whole_game]
    if len(still) > 1:
        mixed = [types[piece] for piece in still]
        draws.shuffle(mixed)
        changes = {piece: kind for piece, kind in zip(still, mixed) if types[piece] != kind}
        if changes:
            tries.append({
                "kind": "all_shuffled", "changes": changes, "until": whole_game,
                "could_show": any(
                    noted_from.get(piece, 10**9) < whole_game
                    and (types[piece] in (BOMB, FLAG)) != (kind in (BOMB, FLAG))
                    for piece, kind in changes.items()
                ),
            })
    return tries


def len_of_game(hidden_until: dict) -> int:
    """A flag only leaves play by ending the game, so one side's flag is always hidden to the end."""
    return max(hidden_until.values())


def replay_as_seen(watcher: int, red, blue, rules, game: dict, until: int):
    """What `watcher` may see after each move, up to `until`: inputs, legal moves, board, new log lines.

    Each log line is compared once, when it is written. Stops where the game ends.
    """
    from stratego.engine.events import filter_events_for_observer, public_board_view, public_setup_view
    from stratego.engine.legal_moves import generate_actions_for_player
    from stratego.engine.observation import build_observation
    from stratego.engine.state import create_game
    from stratego.engine.transition import apply_action

    state = create_game(red, blue, rules=rules, game_id=game["game_id"])
    news: "list[dict]" = []
    for move in range(until + 1):
        if state.terminal:
            return
        yield {
            "inputs": build_observation(state, watcher),
            "legal_moves": generate_actions_for_player(state, watcher),
            "board": public_board_view(state, watcher),
            "starting_board": public_setup_view(state, watcher),
            "log": filter_events_for_observer(news, watcher),
        }
        if move < until:
            news = apply_action(state, game["actions"][move])


def check_game(task: "tuple[dict, str]") -> dict:
    import numpy as np

    game, notes = task
    red, blue = setups_of(game)
    rules = rules_for("new", notes)
    hidden_until, noted_from = last_hidden_position(game, red, blue, rules)
    found = {kind: Counter() for kind in KINDS}
    examples = []
    for watcher in (0, 1):
        draws = random.Random(f"{game['game_id']} {watcher}")
        attempts = swaps_to_try(watcher, red, blue, hidden_until, noted_from, draws)
        # Every swap is compared with the same real game, so that one is replayed once.
        longest = max(attempt["until"] for attempt in attempts)
        real = list(replay_as_seen(watcher, red, blue, rules, game, longest))
        for attempt in attempts:
            armies = [list(red), list(blue)]
            for piece, kind in attempt["changes"].items():
                armies[piece // 40][piece % 40] = kind
            count = found[attempt["kind"]]
            count["swaps"] += 1
            count["swaps_where_the_hint_could_show"] += attempt["could_show"]
            differs, compared = False, 0
            swapped = replay_as_seen(watcher, *map(tuple, armies), rules, game, attempt["until"])
            for move, (one, two) in enumerate(zip(real, swapped)):
                compared += 1
                parts = [part for part in one if part != "inputs" and one[part] != two[part]]
                if not np.array_equal(one["inputs"], two["inputs"]):
                    parts.append("inputs")
                if not parts:
                    continue
                differs = True
                gap = np.abs(one["inputs"] - two["inputs"]).reshape(127, -1).max(axis=1)
                inputs = np.nonzero(gap)[0].tolist()
                count["positions_that_differ"] += 1
                count["differences_outside_the_note"] += bool(set(inputs) - NOTE_INPUTS) or bool(
                    set(parts) - {"inputs", "log"})
                if not examples:
                    examples.append({"game_id": game["game_id"], "watcher": watcher, "move": move,
                                     "kind": attempt["kind"], "inputs": inputs, "parts": sorted(parts)})
            count["positions"] += compared
            # The last position of a finished game isn't compared, because nobody moves in it. Anything
            # shorter than that means the swap itself ended a game early, by changing who can still move.
            count["swaps_that_ended_a_game_early"] += compared < min(attempt["until"] + 1, len(real))
            count["swaps_the_ai_could_see"] += differs
    return {"found": found, "examples": examples}


def run_swaps(games: "list[dict]", workers: int) -> dict:
    # The old notes only have to show that the check can find the hint, so fewer games are enough.
    report = {}
    with mp.get_context("spawn").Pool(workers, _start_worker, (str(ROOT),)) as pool:
        for notes, sample in (("fair", games), ("old", games[: max(1, len(games) // 7)])):
            totals, examples = {kind: Counter() for kind in KINDS}, []
            for answer in pool.imap_unordered(check_game, [(game, notes) for game in sample], chunksize=4):
                for kind in KINDS:
                    totals[kind].update(answer["found"][kind])
                examples += answer["examples"]
            examples.sort(key=lambda example: (example["game_id"], example["watcher"]))
            report[f"{notes}_notes"] = {
                "games": len(sample), **{kind: dict(sorted(totals[kind].items())) for kind in KINDS},
                "examples": examples[:5],
            }
    return report


# -- same as before --------------------------------------------------------------


def what_was_seen(task: "tuple[dict, tuple, str, str]") -> "tuple[str, tuple]":
    """A game's id, and one code each for the inputs and the move log both players saw in it."""
    from stratego.engine.events import filter_events_for_observer
    from stratego.engine.legal_moves import legal_actions
    from stratego.engine.observation import build_observation
    from stratego.engine.state import create_game
    from stratego.engine.transition import apply_action

    game, (red, blue), rules_name, notes = task
    shown_as_old = notes == "fair_shown_as_old"
    if shown_as_old:
        from stratego.engine.snapshot import with_old_notes
    state = create_game(red, blue, rules=rules_for(rules_name, "fair" if shown_as_old else notes),
                        game_id=game["game_id"])
    inputs = hashlib.sha256()
    for action in [None, *game["actions"]]:
        if action is not None:
            apply_action(state, action)
        shown = with_old_notes(state) if shown_as_old else state
        for watcher in (0, 1):
            inputs.update(build_observation(shown, watcher).tobytes())
        inputs.update(json.dumps(legal_actions(shown)).encode())
    log = hashlib.sha256()
    for watcher in (0, 1):
        log.update(json.dumps(filter_events_for_observer(state.events, watcher), sort_keys=True).encode())
    if (state.terminal_reason, state.total_moves) != (game["terminal_reason"], game["plies"]):
        raise RuntimeError(f"{game['game_id']} ended differently: {state.terminal_reason}, {state.total_moves}")
    return game["game_id"], (inputs.hexdigest(), log.hexdigest())


def unpack(commit: str, folder: Path) -> Path:
    folder.mkdir(parents=True)
    packed = subprocess.run(["git", "archive", commit], cwd=ROOT, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=packed, check=True)
    return folder


def run_comparisons(before: str, laptop: str, how_many: int, workers: int) -> dict:
    sys.path.insert(0, str(ROOT))
    games = {rules: read_games(rules, how_many) for rules in ("old", "new")}
    boards = {rules: [setups_of(game) for game in games[rules]] for rules in games}
    with tempfile.TemporaryDirectory() as place:
        copies = {
            "now": ROOT,
            "before": unpack(before, Path(place) / "before"),
            "laptop": unpack(laptop, Path(place) / "laptop" / "webapp2").parent,
        }
        wanted = {
            "now": [("old", "as_is"), ("new", "old"), ("new", "fair"), ("new", "fair_shown_as_old")],
            "before": [("old", "as_is"), ("new", "as_is")],
            "laptop": [("new", "laptop_old"), ("new", "laptop_fair")],
        }
        seen = {}
        for copy, kinds in wanted.items():
            with mp.get_context("spawn").Pool(workers, _start_worker, (str(copies[copy].resolve()),)) as pool:
                for rules, notes in kinds:
                    tasks = [(game, board, rules, notes) for game, board in zip(games[rules], boards[rules])]
                    seen[copy, rules, notes] = dict(pool.imap_unordered(what_was_seen, tasks, chunksize=8))

    def same(one, two, parts=(0, 1)) -> dict:
        first, second = seen[one], seen[two]
        assert first.keys() == second.keys()
        alike = sum(all(first[game][part] == second[game][part] for part in parts) for game in first)
        return {"games": len(first), "exactly_the_same": alike}

    return {
        "old rules: now and before the fix": same(("now", "old", "as_is"), ("before", "old", "as_is")),
        "new rules, old notes: now and before the fix": same(("now", "new", "old"), ("before", "new", "as_is")),
        "new rules, old notes: now and the laptop": same(("now", "new", "old"), ("laptop", "new", "laptop_old")),
        "new rules, fair notes: now and the laptop": same(("now", "new", "fair"), ("laptop", "new", "laptop_fair")),
        "a fair game shown to an older AI, and the same game with old notes (inputs only)": same(
            ("now", "new", "fair_shown_as_old"), ("now", "new", "old"), parts=(0,)),
        "fair notes and old notes, which should differ": same(("now", "new", "fair"), ("now", "new", "old")),
    }


def _start_worker(code: str) -> None:
    """Use the copy of the game's code in `code`, and nothing else."""
    sys.path[:] = [code] + [entry for entry in sys.path if Path(entry or ".").resolve() not in (ROOT, ROOT / "scripts")]
    if (Path(code) / "webapp2" / "__init__.py").is_file():
        import webapp2  # noqa: F401  the laptop game puts its own engine first
    elif Path(code) == ROOT:
        os.chdir(ROOT)
    import stratego

    home = Path(stratego.__file__).resolve()
    if Path(code).resolve() not in home.parents:
        raise SystemExit(f"loaded the game's code from {home}, not from {code}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", required=True, help="the commit just before the fix")
    parser.add_argument("--laptop", required=True, help="the laptop game's commit")
    parser.add_argument("--out", required=True)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    arguments = parser.parse_args()
    began = time.time()
    report = {"games_file": str(GAMES), "before": arguments.before, "laptop": arguments.laptop}
    report["swaps"] = run_swaps(read_games("new", arguments.games), arguments.workers)
    print(f"swaps done after {time.time() - began:.0f} seconds", flush=True)
    report["same_as_before"] = run_comparisons(
        arguments.before, arguments.laptop, arguments.games, arguments.workers)
    report["seconds"] = round(time.time() - began)
    print(json.dumps(report, indent=2))
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "proof.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
