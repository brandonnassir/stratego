"""Turns an AI version's model file into moves.

It is used in two ways:

- The game imports it, for versions that work with the game's own engine.
- It runs as a separate helper program, for versions that bring their own code
  (a `code/` or `player.py` in the version's folder). The helper answers one
  line of JSON per question. That way a new model can use an engine, network or
  look-ahead this game has never heard of, and the game never has to change.

Because of the second use, this file imports nothing else from `webapp2`, and
only uses parts of `stratego` that have been stable since Phase 12.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

#: How far ahead a version looks. "boards" is how many guesses at the hidden
#: pieces it tries, "moves" how many moves it plays forward on each. Normal and
#: strong are the two settings the current version was tested with (Phase 15).
LOOK_AHEAD = {
    "none": None,
    "normal": {"boards": 8, "moves": 4, "candidates": 8, "seconds": 2.0},
    "strong": {"boards": 32, "moves": 8, "candidates": 8, "seconds": 5.0},
}

#: How much a move's prior counts next to its look-ahead value (Phase 12's beta).
PRIOR_WEIGHT = 0.1


class VersionFileError(ValueError):
    """A version's files can't be used, with a reason a person can act on."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def read_look_ahead(value) -> "dict | None":
    """Turn "none", "normal", "strong" or a dictionary into one full setting."""
    if value is None:
        value = "normal"
    if isinstance(value, str):
        if value not in LOOK_AHEAD:
            raise VersionFileError(
                f'look_ahead is "{value}", but it has to be one of '
                + ", ".join(f'"{name}"' for name in LOOK_AHEAD)
            )
        chosen = LOOK_AHEAD[value]
        return None if chosen is None else dict(chosen)
    if not isinstance(value, dict):
        raise VersionFileError("look_ahead has to be a word or a set of numbers")
    unknown = sorted(set(value) - set(LOOK_AHEAD["normal"]))
    if unknown:
        raise VersionFileError(f"look_ahead has settings I don't know: {', '.join(unknown)}")
    setting = dict(LOOK_AHEAD["normal"])
    for name, given in value.items():
        if isinstance(given, bool) or not isinstance(given, (int, float)) or given <= 0:
            raise VersionFileError(f"look_ahead {name} has to be a number above zero")
        setting[name] = float(given) if name == "seconds" else int(given)
    return setting


# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------


def read_model_file(path: "Path | str") -> dict:
    """The model inside a `.pt` file, without running any code from the file.

    Training files keep the playable model next to a lot of training bookkeeping:
    under `model` in Phase 8's files, under `model_state` in Phase 9's and Phase
    14's. Those are unwrapped, so either kind can be dropped in.
    """
    import torch

    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise VersionFileError(
            f"{path.name} can't be read as a model file. It may be damaged, still "
            f"copying, or a training file that needs exporting first ({type(error).__name__})"
        ) from error
    if isinstance(payload, dict) and "state_dict" not in payload:
        for key in ("model", "model_state"):
            inner = payload.get(key)
            if isinstance(inner, dict) and "state_dict" in inner:
                payload = inner
                break
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise VersionFileError(f"{path.name} opens, but there is no playable model in it")
    return payload


def build_model(payload: dict, *, device: str = "cpu", source: str = "the model file"):
    """`(model, facts)` from a model payload, checked by the engine's own loader."""
    import torch
    from stratego.model.checkpoint import (
        architecture_registration,
        validate_checkpoint_payload,
    )

    metadata = validate_checkpoint_payload(payload, source=source)
    registration = architecture_registration(payload["model_architecture_id"])
    config = registration.config_from_dict(payload["model_configuration"])
    model = registration.build(config)
    model.load_state_dict(
        {name: tensor.to(torch.float32) for name, tensor in payload["state_dict"].items()},
        strict=True,
    )
    model = model.to(device=torch.device(device), dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    return model, metadata


# ---------------------------------------------------------------------------
# Choosing a move
# ---------------------------------------------------------------------------


def _seed(purpose: str, state) -> int:
    """The same game and move number always give the same seed."""
    text = f"{purpose}:{state.game_id}:{state.total_moves}"
    digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def pick_varied(state, actions: "list[int]", scores: "list[float]", *, favorite: int,
                amount: float, within: "float | None" = None) -> int:
    """The favorite, or with varied moves a draw that prefers better scores.

    `amount` is Phase 16's tau. `within` keeps the draw to moves scored at most
    that far below the best one, so variety never costs a clear mistake. The
    draw depends on the game's id and move number, so it differs from game to
    game but a saved game can be replayed exactly.
    """
    if amount <= 0 or len(actions) < 2:
        return favorite
    import numpy as np

    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all():
        return favorite
    weights = np.exp((values - values.max()) / amount)
    if within is not None:
        weights = weights * (values >= values.max() - within)
    draw = np.random.Generator(np.random.PCG64(_seed("varied", state))).random()
    index = int(np.searchsorted(np.cumsum(weights / weights.sum()), draw, side="right"))
    if index >= len(actions) or weights[index] == 0:
        return favorite  # rounding at the very end of the draw
    return actions[index]


class ModelPlayer:
    """One model, with or without look-ahead.

    The look-ahead is the project's own (Phase 12), and it guesses hidden pieces
    by counting what is still unaccounted for. That needs no second model, so it
    works for any version the day it is trained. If the look-ahead runs out of
    time or fails, the model's own favorite move is played, so a game is never
    lost to a technical problem.
    """

    def __init__(self, model, *, look_ahead: "dict | None", varied_moves: float = 0.0,
                 varied_within: "float | None" = None, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.look_ahead = look_ahead
        self.varied_moves = float(varied_moves or 0.0)
        self.varied_within = varied_within
        self._lock = threading.Lock()
        self._search = None
        if look_ahead:
            from stratego.search.phase12.contract import Phase12SearchConfig
            from stratego.search.phase12.engine import Phase12SearchEngine
            from stratego.search.phase12.providers import RemainingCountBeliefProvider

            self._search = Phase12SearchEngine(
                model,
                RemainingCountBeliefProvider(),
                Phase12SearchConfig(
                    "laptop",
                    worlds=look_ahead["boards"],
                    rollout_depth=look_ahead["moves"],
                    max_root_candidates=look_ahead["candidates"],
                ),
                device=device,
            )

    def choose(self, state, *, quick: bool = False) -> dict:
        """One move for whoever's turn it is. `quick` skips the look-ahead."""
        started = time.perf_counter()
        problem = None
        with self._lock:
            if self._search is not None and not quick:
                try:
                    decision = self._search.choose_action(
                        state,
                        seed=_seed("boards", state),
                        deadline=started + self.look_ahead["seconds"],
                    )
                    action = self._pick(
                        state,
                        [int(option.absolute_action_id) for option in decision.candidates],
                        [float(option.score) for option in decision.candidates],
                        favorite=int(decision.selected_action_id),
                    )
                    return self._answer(action, started, looked_ahead=True,
                                        favorite=int(decision.selected_action_id))
                except Exception as error:  # noqa: BLE001 - play on without look-ahead
                    slow = type(error).__name__ == "Phase12SearchTimeout"
                    problem = "ran out of time" if slow else f"{type(error).__name__}: {error}"
            action, favorite = self._without_look_ahead(state, varied=not quick)
        return self._answer(action, started, looked_ahead=False, favorite=favorite, problem=problem)

    @staticmethod
    def _answer(action: int, started: float, *, looked_ahead: bool, favorite: int,
                problem=None) -> dict:
        return {
            "action": int(action),
            "favorite": int(favorite),
            "seconds": round(time.perf_counter() - started, 4),
            "looked_ahead": looked_ahead,
            "problem": problem,
        }

    def _without_look_ahead(self, state, *, varied: bool) -> "tuple[int, int]":
        """The move, and the model's favorite."""
        import torch
        from stratego.engine.legal_moves import legal_action_mask, legal_actions
        from stratego.engine.observation import build_observation
        from stratego.model.action_frame import model_action_to_absolute
        from stratego.model.policy_adapter import (
            DECISION_MODE_GREEDY,
            prepare_legality,
            select_action,
        )
        from stratego.model.tokenization import (
            observation_batch_from_numpy,
            observation_to_tokens,
        )

        player = state.acting_player
        legal = legal_actions(state)
        batch = observation_batch_from_numpy(
            [build_observation(state, player)], device=self.device
        )
        with torch.no_grad():
            outputs = self.model(observation_to_tokens(batch))
        logits = outputs.policy_logits.detach().to("cpu", torch.float32)[0]
        legality = prepare_legality(legal, legal_action_mask(state, legal), player)
        favorite = int(
            select_action(logits, legality, decision_mode=DECISION_MODE_GREEDY).absolute_action_id
        )
        if not (varied and self.varied_moves > 0):
            return favorite, favorite
        options = list(legality.model)
        action = self._pick(
            state,
            [int(model_action_to_absolute(option, player)) for option in options],
            [PRIOR_WEIGHT * float(logits[option]) for option in options],
            favorite=favorite,
        )
        return action, favorite

    def _pick(self, state, actions: "list[int]", scores: "list[float]", *, favorite: int) -> int:
        return pick_varied(state, actions, scores, favorite=favorite,
                           amount=self.varied_moves, within=self.varied_within)


# ---------------------------------------------------------------------------
# Following a game
# ---------------------------------------------------------------------------


class Board:
    """One game, kept in step with a list of moves.

    Give it the whole list every time. It plays only what is new, and starts
    over when a move was taken back, so it can't drift from the real game.
    """

    def __init__(self, red_setup, blue_setup, rules, game_id: str) -> None:
        self._start = (tuple(red_setup), tuple(blue_setup), rules, str(game_id))
        self._state = None

    def after(self, actions: "list[int]"):
        from stratego.engine.state import create_game
        from stratego.engine.transition import apply_action

        done = [] if self._state is None else self._state.action_history
        if self._state is None or list(actions[: len(done)]) != list(done):
            red, blue, rules, game_id = self._start
            self._state = create_game(red, blue, rules=rules, game_id=game_id)
            done = []
        for action in actions[len(done):]:
            apply_action(self._state, int(action))
        return self._state


def rules_from_description(described: dict):
    """The rules object for a game, in the words of whichever engine is loaded."""
    from stratego.engine import constants

    version = described["rules_version"]
    known = getattr(constants, "SUPPORTED_RULES_VERSIONS", (constants.RULES_VERSION,))
    if version not in known:
        raise VersionFileError(
            f"this version's own code doesn't know the rules this game uses ({version})"
        )
    names_repetition = getattr(constants, "repetition_rules_enabled_for", None)
    repetition = bool(names_repetition(version)) if names_repetition else False
    return constants.RulesConfig(
        rules_version=version,
        first_player=int(described["first_player"]),
        battleless_move_limit=int(described["battleless_move_limit"]),
        absolute_move_limit=int(described["absolute_move_limit"]),
        two_square_rule_enabled=repetition,
        continuous_chasing_rule_enabled=repetition,
        context=str(described.get("context", "evaluation")),
    )


def notes_this_code_writes(rules) -> "str | None":
    """Whether the loaded engine has the bomb fix: "fixed", "old", or None if unsure.

    When a piece stands next to an enemy and doesn't attack, the engine writes a
    note about it. The old engine skipped bombs. This plays random moves until a
    bomb was in that spot often enough to tell, on boards made the same way real
    games are, so it tests what a version will really be given.
    """
    import random

    skipped = 0
    try:
        from stratego.engine.constants import BOMB
        from stratego.engine.coordinates import NEIGHBOURS
        from stratego.engine.legal_moves import legal_actions
        from stratego.engine.setup import random_setup

        for seed in range(60):
            draws = random.Random(seed)
            red, blue = random_setup(draws, 0), random_setup(draws, 1)
            board, actions = Board(red, blue, rules, f"notes{seed}"), []
            for _move in range(80):
                state = board.after(actions)
                if state.terminal:
                    break
                mover = state.acting_player
                bombs = [
                    piece.piece_id
                    for piece in state.pieces_of(mover)
                    if piece.alive and piece.true_type == BOMB and any(
                        state.board[square] is not None
                        and state.pieces[state.board[square]].owner != mover
                        for square in NEIGHBOURS[piece.current_square]
                    )
                ]
                actions.append(draws.choice(legal_actions(state)))
                state = board.after(actions)
                if any(state.behavior_event(bomb, "declined_attack") for bomb in bombs):
                    return "fixed"
                skipped += len(bombs)
                if skipped >= 20:
                    return "old"
    except Exception:  # noqa: BLE001 - an engine too different to be asked this way
        return None
    return None


# ---------------------------------------------------------------------------
# The helper program
# ---------------------------------------------------------------------------


class _Helper:
    """Answers the game's questions for one version that brings its own code."""

    def __init__(self, folder: Path, settings: dict) -> None:
        self.folder = folder
        self.settings = settings
        self.player = None
        self.facts: dict = {}
        self.boards: "dict[str, Board]" = {}

    def load(self, question: dict) -> dict:
        own = self.folder / "player.py"
        if own.is_file():
            spec = importlib.util.spec_from_file_location("version_player", own)
            module = importlib.util.module_from_spec(spec)
            sys.modules["version_player"] = module
            spec.loader.exec_module(module)
            self.player = module.load(self.folder, dict(self.settings))
            self.facts = {"own_player": True}
            return {"facts": self.facts}

        import torch

        # One thread, like the rest of the game: the look-ahead limits assume it.
        torch.set_num_threads(1)
        payload = read_model_file(self.folder / self.settings["model"])
        device = self.settings.get("device") or "cpu"
        model, metadata = build_model(payload, device=device, source=self.settings["model"])
        self.player = ModelPlayer(
            model,
            look_ahead=read_look_ahead(self.settings.get("look_ahead")),
            varied_moves=self.settings.get("varied_moves") or 0.0,
            varied_within=self.settings.get("varied_within"),
            device=device,
        )
        self.facts = {
            "own_player": False,
            "parameters": int(model.parameter_count()),
            "rules_version": metadata.get("rules_version"),
            "observation_version": metadata.get("observation_version"),
        }
        if question.get("rules"):
            self.facts["bomb_hint"] = notes_this_code_writes(
                rules_from_description(question["rules"])
            )
        return {"facts": self.facts}

    def move(self, question: dict) -> dict:
        if self.player is None:
            self.load({})
        game = question["game"]
        board = self.boards.get(game["game_id"])
        if board is None:
            if len(self.boards) >= 8:
                self.boards.pop(next(iter(self.boards)))
            board = Board(
                game["red_setup"],
                game["blue_setup"],
                rules_from_description(game["rules"]),
                game["game_id"],
            )
            self.boards[game["game_id"]] = board
        state = board.after(game["actions"])
        started = time.perf_counter()
        if isinstance(self.player, ModelPlayer):
            return self.player.choose(state, quick=bool(question.get("quick")))
        answer = self.player.choose(state)
        if not isinstance(answer, dict):
            answer = {"action": int(answer)}
        answer.setdefault("seconds", round(time.perf_counter() - started, 4))
        answer.setdefault("looked_ahead", None)
        answer.setdefault("problem", None)
        return answer

    def answer(self, question: dict) -> dict:
        ask = question.get("ask")
        if ask == "load":
            return self.load(question)
        if ask == "move":
            return self.move(question)
        raise VersionFileError(f"unknown question {ask!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plays one AI version for the game.")
    parser.add_argument("--folder", required=True)
    parser.add_argument("--settings", required=True, help="the version's settings, as JSON")
    arguments = parser.parse_args()

    # Answers go out on the real standard output. Anything the version's code
    # prints is sent to the error stream, where it can't be mistaken for one.
    answers = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    helper = _Helper(Path(arguments.folder), json.loads(arguments.settings))
    # The loop ends by itself when the game closes this program's input.
    for line in sys.stdin:
        if not line.strip():
            continue
        question = json.loads(line)
        try:
            answer = dict(helper.answer(question), ok=True)
        except Exception as error:  # noqa: BLE001 - reported to the game
            answer = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        answer["id"] = question.get("id")
        answers.write(json.dumps(answer) + "\n")
        answers.flush()
    return 0


if __name__ == "__main__":
    # This file sits next to the game's own modules. Take that folder off the
    # path so the version's code can only find its own.
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [entry for entry in sys.path if entry and str(Path(entry).resolve()) != here]
    raise SystemExit(main())
