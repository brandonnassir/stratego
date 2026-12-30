"""Finds the AI versions in `ai_versions/` and works out what changed.

Drop a model file or a folder into `ai_versions/`. While the setup page is open
this module looks every few seconds, so there is nothing to restart and no list
to edit. For each new arrival it:

1. waits until the copy is finished,
2. reads the model and the folder's `about.json`,
3. compares it with the version before it and says what changed,
4. test-plays it: four quick games against random moves and one real move for
   each color, so a broken file shows up here and not in your game,
5. gives it a fingerprint made from everything that affects how it plays.

Saved games are scored by fingerprint, not by name. Replace a file with a new
model under the same name and it counts as a new version with a fresh score. The
same model under two names shares one score.

What the folder can hold is described in `ai_versions/README.md`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path

from stratego.engine.constants import (
    EVALUATION_RULES_V2,
    OBSERVATION_VERSION,
    PLAYER_NAMES,
    RULES_VERSION,
    SUPPORTED_RULES_VERSIONS,
)

from .ai_player import (
    ModelPlayer,
    VersionFileError,
    build_model,
    read_look_ahead,
    read_model_file,
)
from .bomb_fix import FIXED, HINTS, OLD

VERSIONS_FOLDER = Path(__file__).resolve().parent / "ai_versions"
LOG_NAME = "versions_log.json"

ID_PREFIX = "version_"

#: The version that was already in the game when this folder was added.
CURRENT_ID = "phase15_search_selected"
CURRENT_NAME = "Current version"

#: Counted games to play: 10 for the starting line, 20 for every new version.
STARTING_LINE_GAMES = 10
EXAM_GAMES = 20

#: Labels a model file can carry for how its inputs were made. The first is
#: every model up to Phase 18. The second is the label agreed for models
#: trained after the bomb fix (same 127 inputs, fixed notes).
BOMB_HINT_BY_LABEL = {OBSERVATION_VERSION: OLD, "observation_v2_2_127ch": FIXED}

BOARDS = {
    "library": "the setup library",
    "walled_in": "library setups with the flag walled in by bombs",
    "random": "fully random setups",
    "random_walled_in": "random setups with the flag walled in by bombs",
}
SETUP_SOURCE_FOR_BOARDS = {
    "library": "library",
    "walled_in": "walled_in",
    "random": "random",
    "random_walled_in": "random_walled_in",
}

ABOUT_KEYS = {
    "name", "made", "what_changed", "model", "same_model_as", "look_ahead",
    "varied_moves", "varied_within", "boards", "bomb_hint", "games_to_play", "device",
}

#: The day the bomb fix was approved. A model saved later that still carries the
#: old label gets a warning, because the label may simply not have been updated.
BOMB_FIX_DAY = "2026-12-30"

#: A new arrival has to stop changing for this long before it is read.
SETTLE_SECONDS = 1.5

#: How long a quick test game may get before it is called a draw.
TEST_GAME_MOVES = 1500

#: Quick games against random moves for a new arrival. Measured on the current
#: model: it wins 59 of 60 on library setups, so missing one of four is luck and
#: missing two is worth a warning.
QUICK_GAMES = 4

_IGNORED = re.compile(r"^(\.|_|README|versions_log)|\.(crdownload|download|part|tmp|icloud)$", re.I)


# ---------------------------------------------------------------------------
# Reading one version
# ---------------------------------------------------------------------------


class Version:
    """One dropped file or folder, read and understood."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.folder = path if path.is_dir() else None
        self.about, self.warnings = self._read_about()
        self.name = str(self.about.get("name") or _name_from(path)).strip()[:80]
        self.id = ID_PREFIX + _slug(path)
        self.look_ahead = read_look_ahead(self.about.get("look_ahead"))
        self.varied_moves = _number(self.about, "varied_moves", 0.0, low=0.0, high=10.0)
        self.varied_within = (
            _number(self.about, "varied_within", None, low=0.0, high=10.0)
            if "varied_within" in self.about else None
        )
        if self.varied_within is not None and not self.varied_moves:
            raise VersionFileError("varied_within only means something together with varied_moves")
        self.games_to_play = int(_number(self.about, "games_to_play", EXAM_GAMES, low=1, high=200))
        self.device = str(self.about.get("device") or "cpu")
        self.same_model = self._same_model()
        self.own_code = self._has_own_code()
        self.boards, self.boards_file = self._read_boards()
        self.model_file = None if self.same_model else self._find_model()
        self.facts = self._read_facts()
        self.bomb_hint = self.facts["bomb_hint"]
        self.fingerprint = self._fingerprint()

    # -- the parts ---------------------------------------------------------

    def _read_about(self) -> "tuple[dict, list[str]]":
        if self.folder is None:
            return {}, []
        file = self.folder / "about.json"
        if not file.is_file():
            return {}, []
        try:
            about = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise VersionFileError(f"about.json can't be read: {error}") from error
        if not isinstance(about, dict):
            raise VersionFileError("about.json has to be a set of named values")
        unknown = sorted(set(about) - ABOUT_KEYS)
        warnings = [f"about.json has something I don't know: {', '.join(unknown)}"] if unknown else []
        return about, warnings

    def _same_model(self) -> bool:
        value = self.about.get("same_model_as")
        if value is None:
            return False
        if str(value).lower() not in ("current", CURRENT_ID, CURRENT_NAME.lower()):
            raise VersionFileError(f'same_model_as can only be "current", not "{value}"')
        for key in ("model", "look_ahead", "bomb_hint"):
            if key in self.about:
                raise VersionFileError(
                    f'"{key}" can\'t be combined with same_model_as; the model is used as it is'
                )
        return True

    def _has_own_code(self) -> bool:
        if self.folder is None:
            return False
        from .own_code import code_root

        return code_root(self.folder) is not None or (self.folder / "player.py").is_file()

    def _read_boards(self) -> "tuple[str, Path | None]":
        value = str(self.about.get("boards") or "library")
        if value in BOARDS:
            return value, None
        if self.folder is not None and value.endswith(".json"):
            file = (self.folder / value).resolve()
            if file.parent == self.folder.resolve() and file.is_file():
                from .setup_sources import SetupSourceError, read_boards_file

                try:
                    read_boards_file(file)
                except SetupSourceError as error:
                    raise VersionFileError(str(error)) from error
                return "own", file
            raise VersionFileError(f"about.json names {value} for its boards, but it isn't there")
        raise VersionFileError(
            f'boards is "{value}", but it has to be one of '
            + ", ".join(f'"{name}"' for name in BOARDS)
            + " or a .json file in the folder"
        )

    def _find_model(self) -> "Path | None":
        if self.folder is None:
            return self.path
        named = self.about.get("model")
        if named:
            file = (self.folder / str(named)).resolve()
            if self.folder.resolve() not in file.parents or not file.is_file():
                raise VersionFileError(f"about.json names {named} as the model, but it isn't there")
            return file
        files = sorted(self.folder.glob("*.pt"))
        main = self.folder / "model.pt"
        if main in files or len(files) == 1:
            return main if main in files else files[0]
        if not files:
            if (self.folder / "player.py").is_file():
                return None  # its own player finds its own files
            raise VersionFileError("there's no model file (.pt) in this folder yet")
        raise VersionFileError(
            "there's more than one .pt file here; name the one that plays model.pt"
        )

    def _read_facts(self) -> dict:
        facts = {
            "weights": None,
            "guesses": "counting" if self.look_ahead else None,
            "parameters": None,
            "saved": None,
            "training_step": None,
            "rules": None,
            "boards": self.boards,
            "look_ahead": self.look_ahead,
            "varied_moves": self.varied_moves,
            "own_code": self.own_code,
            "code": self._code_digest() if self.own_code else None,
            "same_model_as_current": self.same_model,
        }
        if self.varied_within is not None:
            facts["varied_within"] = self.varied_within
        stated = self.about.get("bomb_hint")
        if stated is not None and stated not in HINTS:
            raise VersionFileError(f'bomb_hint is "{stated}", but it has to be "fixed" or "old"')
        if self.same_model:
            facts.update(current_facts(), boards=self.boards, same_model_as_current=True,
                         varied_moves=self.varied_moves)
            return facts
        if self.model_file is None:
            facts["bomb_hint"] = stated or FIXED
            return facts

        payload = read_model_file(self.model_file)
        label = payload.get("observation_version")
        rules = payload.get("rules_version")
        saved = str(payload.get("creation_timestamp") or "")
        facts.update(
            weights=_weights_digest(payload),
            parameters=sum(int(t.numel()) for t in payload["state_dict"].values()),
            saved=saved[:10] or None,
            training_step=payload.get("training_step"),
            rules="old" if rules == RULES_VERSION else "new",
        )
        hint = stated or BOMB_HINT_BY_LABEL.get(label)
        if hint is None:
            if not self.own_code:
                raise VersionFileError(
                    f"this model expects inputs this game doesn't know ({label}). Export it "
                    "with its own code, or say in about.json whether its bomb_hint is "
                    '"fixed" or "old"'
                )
            hint = FIXED
        if stated is None and hint == OLD and saved[:10] > BOMB_FIX_DAY and not self.own_code:
            self.warnings.append(
                "It was saved after the bomb fix but is labelled as trained before it. If it "
                'was trained after the fix, put "bomb_hint": "fixed" in its about.json.'
            )
        if rules not in SUPPORTED_RULES_VERSIONS and not self.own_code:
            raise VersionFileError(
                f"this model was trained under rules this game doesn't know ({rules}). "
                "Export it with its own code"
            )
        facts["bomb_hint"] = hint
        return facts

    # -- identity ----------------------------------------------------------

    def _fingerprint(self) -> str:
        """A short code that changes exactly when something about its play changes."""
        parts = {
            "weights": self.facts["weights"],
            "guesses": self.facts["guesses"],
            "look_ahead": "as current" if self.same_model else self.look_ahead,
            "varied_moves": self.varied_moves,
            "bomb_hint": self.bomb_hint,
            "boards": _digest([self.boards_file]) if self.boards_file else self.boards,
            "code": self.facts["code"],
        }
        if self.varied_within is not None:  # left out otherwise, so older codes stay the same
            parts["varied_within"] = self.varied_within
        return _short(parts)

    def _code_digest(self) -> str:
        from .own_code import code_root

        root = code_root(self.folder)
        files = sorted((root / "stratego").rglob("*.py")) if root else []
        own = self.folder / "player.py"
        if own.is_file():
            # A custom player may read any file in the folder, so all of them count.
            files = sorted(
                file for file in self.folder.rglob("*")
                if file.is_file() and "__pycache__" not in file.parts
                and not file.name.startswith(".") and file.name != "about.json"
            )
        return _digest(files, relative_to=self.folder)

    # -- playing -----------------------------------------------------------

    def settings(self) -> dict:
        """What a helper program needs to load this version."""
        model = self.model_file
        return {
            "model": None if model is None else os.path.relpath(model.resolve(), self.folder.resolve()),
            "look_ahead": self.look_ahead if self.look_ahead else "none",
            "varied_moves": self.varied_moves,
            "varied_within": self.varied_within,
            "device": self.device,
        }

    def describe(self) -> str:
        """One line for the opponent picker."""
        facts = self.facts
        bits = []
        if facts["same_model_as_current"]:
            bits.append("The current version's model and look-ahead")
        else:
            size = f" with {_count(facts['parameters'])} adjustable numbers" if facts["parameters"] else ""
            bits.append(f"A model{size}")
            if self.look_ahead:
                bits.append(
                    f"looks {self.look_ahead['moves']} moves ahead on "
                    f"{self.look_ahead['boards']} guesses at your pieces"
                )
            else:
                bits.append("plays its first instinct, with no look-ahead")
        if self.varied_moves:
            bits.append(f"varies its moves (set to {self.varied_moves:g})")
        bits.append(f"plays from {BOARDS.get(self.boards, 'its own list of setups')}")
        return ", ".join(bits) + "."


_CURRENT: "dict | None" = None


def current_facts() -> dict:
    """The same facts for the version the game already had."""
    global _CURRENT
    if _CURRENT is None:
        from .phase15 import _checkpoint_paths, _read_candidate

        try:
            record = _read_candidate()
            payload = read_model_file(_checkpoint_paths(record)[0])
            weights = _weights_digest(payload)
            guesses = record["belief_model"]["state_digest"][:24]
        except Exception:  # noqa: BLE001 - the older model isn't on this computer
            weights, guesses = None, None
        _CURRENT = {
            "weights": weights,
            "guesses": guesses,
            "parameters": 863_959,
            "saved": "2026-08-22",
            "training_step": 121_156,
            "rules": "old",
            "bomb_hint": OLD,
            "boards": "library",
            "look_ahead": {"boards": 8, "moves": 4, "candidates": 8, "seconds": 0.91},
            "varied_moves": 0.0,
            "own_code": False,
            "code": None,
            "same_model_as_current": True,
        }
    return dict(_CURRENT)


def current_fingerprint(look_ahead: "str | None" = "as current") -> str:
    """The current version's own fingerprint, made the same way as a dropped one's."""
    facts = current_facts()
    return _short(
        {
            "weights": facts["weights"],
            "guesses": facts["guesses"] if look_ahead else None,
            "look_ahead": look_ahead,
            "varied_moves": 0.0,
            "bomb_hint": OLD,
            "boards": "library",
            "code": None,
        }
    )


# ---------------------------------------------------------------------------
# What changed
# ---------------------------------------------------------------------------


def what_changed(facts: dict, before: dict, before_name: str) -> "list[str]":
    """The differences between two versions, in plain sentences."""
    changes = []
    if facts.get("weights") and facts["weights"] == before.get("weights"):
        changes.append(f"Same model as {before_name}.")
    elif facts.get("weights"):
        when = f", saved {_day(facts['saved'])}" if facts.get("saved") else ""
        changes.append(f"New model{when}.")

    now, then = facts.get("parameters"), before.get("parameters")
    if now and then and abs(now - then) > 0.01 * then:
        size = "Bigger" if now > then else "Smaller"
        changes.append(f"{size} network: {_count(now)} adjustable numbers instead of {_count(then)}.")

    if facts["bomb_hint"] != before["bomb_hint"]:
        changes.append(
            "Trained after the bomb fix, so it no longer gets a hint about which hidden "
            "pieces can't move."
            if facts["bomb_hint"] == FIXED
            else "Trained before the bomb fix, so it still gets the old hint about bombs."
        )
    if facts.get("rules") and before.get("rules") and facts["rules"] != before["rules"]:
        changes.append(
            "Trained under the new rules (no shuffling, no endless chasing)."
            if facts["rules"] == "new" else "Trained under the old rules."
        )
    if facts["boards"] != before["boards"]:
        new = BOARDS.get(facts["boards"], "its own list of setups")
        old = BOARDS.get(before["boards"], "its own list of setups")
        changes.append(f"Its army now comes from {new} (before: {old}).")

    now, then = facts.get("look_ahead"), before.get("look_ahead")
    if bool(now) != bool(then):
        changes.append("Looks ahead before it moves." if now else "Plays without look-ahead.")
    elif now and then and (now["boards"], now["moves"]) != (then["boards"], then["moves"]):
        changes.append(
            f"Looks {now['moves']} moves ahead on {now['boards']} guesses at your pieces "
            f"(before: {then['moves']} moves, {then['boards']} guesses)."
        )
    if now and then and facts.get("guesses") == "counting" != before.get("guesses"):
        changes.append(
            "Guesses your hidden pieces by counting what's left, without the second model "
            f"{before_name} uses for that."
        )
    if facts.get("varied_moves", 0) != before.get("varied_moves", 0):
        changes.append(
            f"Varies its moves instead of always playing its favorite (set to {facts['varied_moves']:g})."
            if facts.get("varied_moves") else "Always plays its favorite move."
        )
    if facts.get("own_code") and not before.get("own_code"):
        changes.append("Brings its own code.")
    elif facts.get("own_code") and facts.get("code") != before.get("code"):
        changes.append("Its own code changed.")
    return changes or [f"Plays the same as {before_name}, as far as the files show."]


# ---------------------------------------------------------------------------
# The players the game talks to
# ---------------------------------------------------------------------------


class _VersionPlayer:
    """What every version looks like to the rest of the game."""

    stochastic = False

    def __init__(self, version: Version) -> None:
        self.policy_id = version.id
        self.policy_version = version.fingerprint
        self.description = version.describe()
        self.bomb_hint = version.bomb_hint
        self.varied_moves = version.varied_moves
        self.varied_within = version.varied_within
        self.quick = False


class CurrentModelPlayer(_VersionPlayer):
    """The current version's own player, used with a different setting around it."""

    def choose_on_state(self, state) -> dict:
        from .phase15 import POLICY_IDS, MODE_DIRECT, MODE_SELECTED, build_phase15_policy

        mode = MODE_DIRECT if self.quick else MODE_SELECTED
        return build_phase15_policy(POLICY_IDS[mode]).choose_on_state(
            state, varied_moves=self.varied_moves, varied_within=self.varied_within
        )


class InGamePlayer(_VersionPlayer):
    """A model that works with the game's own engine."""

    def __init__(self, version: Version) -> None:
        super().__init__(version)
        payload = dict(read_model_file(version.model_file))
        # `Version` has already settled which notes this model was trained with,
        # so the loader is told the one label it knows.
        payload["observation_version"] = OBSERVATION_VERSION
        model, _facts = build_model(payload, device=version.device, source=version.path.name)
        self._player = ModelPlayer(
            model,
            look_ahead=version.look_ahead,
            varied_moves=version.varied_moves,
            varied_within=version.varied_within,
            device=version.device,
        )

    def choose_on_state(self, state) -> dict:
        return self._player.choose(state, quick=self.quick)


class OwnCodePlayer(_VersionPlayer):
    """A version that runs with its own code, in a helper program."""

    def __init__(self, version: Version) -> None:
        super().__init__(version)
        from .own_code import HelperProgram

        path, fingerprint = version.path, version.fingerprint

        def still_same() -> bool:
            try:
                return Version(path).fingerprint == fingerprint
            except (VersionFileError, OSError):
                return False

        self.helper = HelperProgram(version.folder, version.settings(), still_same)
        self.said = self.helper.load()
        writes = self.said.get("bomb_hint")
        if writes is not None and writes != version.bomb_hint:
            self.helper.stop()
            raise VersionFileError(
                "its model was trained after the bomb fix, but the code in its folder doesn't "
                "have the fix. Export it again with the code it was trained with"
                if writes == OLD else
                "the code in its folder has the bomb fix, but its model is marked as trained "
                'before it. If it was trained with this code, put "bomb_hint": "fixed" in its '
                "about.json. If not, take the code folder out"
            )

    def choose_from_moves(self, game: dict) -> dict:
        return self.helper.move(game, quick=self.quick)


def build_player(version: Version) -> _VersionPlayer:
    if version.same_model:
        return CurrentModelPlayer(version)
    if version.own_code:
        return OwnCodePlayer(version)
    return InGamePlayer(version)


# ---------------------------------------------------------------------------
# Test-playing a new arrival
# ---------------------------------------------------------------------------


def test_play(player: _VersionPlayer) -> dict:
    """A few quick games against random moves, then one real move for each color."""
    from .opponents import OpponentSeat
    from .setup_sources import generate_setup

    import random

    from stratego.engine.legal_moves import legal_actions
    from stratego.engine.state import create_game
    from stratego.engine.transition import apply_action

    def seat_for(game: int):
        source = "library"
        try:
            red = generate_setup(source, 0, 9100 + game)["setup"]
            blue = generate_setup(source, 1, 9200 + game)["setup"]
        except Exception:  # noqa: BLE001 - no library on this computer
            red = generate_setup("bank", 0, 9100 + game)["setup"]
            blue = generate_setup("bank", 1, 9200 + game)["setup"]
        name = f"test{game}"
        state = create_game(red, blue, rules=EVALUATION_RULES_V2, game_id=name)
        return state, OpponentSeat(
            player, game_id=name, red_setup=red, blue_setup=blue,
            rules=EVALUATION_RULES_V2, policy_seed=1,
        )

    result = {"wins": None, "games": 0, "seconds_per_move": None, "problems": []}
    skip_quick_games = getattr(player, "said", {}).get("own_player", False)
    if not skip_quick_games:
        wins = 0
        player.quick = True
        try:
            for number in range(QUICK_GAMES):
                side = number % 2
                state, seat = seat_for(number)
                draws = random.Random(number)
                while not state.terminal and state.total_moves < TEST_GAME_MOVES:
                    if state.acting_player == side:
                        action = seat.choose(state)[0]
                    else:
                        action = draws.choice(legal_actions(state))
                    apply_action(state, action)
                wins += state.terminal and state.winner == side
        finally:
            player.quick = False
        result.update(wins=wins, games=QUICK_GAMES)

    slowest = 0.0
    for side in (0, 1):
        state, seat = seat_for(QUICK_GAMES + side)
        if side == 1:
            apply_action(state, legal_actions(state)[0])
        _action, _legal, seconds = seat.choose(state)
        slowest = max(slowest, seconds)
        result["problems"].extend(seat.problems)
    result["seconds_per_move"] = round(slowest, 2)
    return result


# ---------------------------------------------------------------------------
# The folder
# ---------------------------------------------------------------------------


class VersionFolder:
    """`ai_versions/`: what's in it, what state each version is in, what changed."""

    def __init__(self, folder: "Path | None" = None, *, test_players: bool = True) -> None:
        self.folder = Path(folder) if folder is not None else VERSIONS_FOLDER
        self.test_players = test_players
        self._lock = threading.RLock()
        self._entries: "dict[str, dict]" = {}
        self._players: "dict[str, _VersionPlayer]" = {}
        self._waiting: "dict[str, tuple]" = {}
        self._zip_problems: "dict[str, str]" = {}
        self._queue: "list[str]" = []
        self._worker: "threading.Thread | None" = None

    # -- looking -----------------------------------------------------------

    def look(self) -> None:
        """Notice what arrived, changed or left. Cheap when nothing did."""
        with self._lock:
            present = set()
            self._unpack_zips()
            for path in self._arrivals():
                present.add(path.name)
                stamp = _stamp(path)
                entry = self._entries.get(path.name)
                if entry is not None and entry["stamp"] == stamp and entry["state"] != "copying":
                    continue
                self._entries[path.name] = self._take_in(path, stamp)
            for gone in set(self._entries) - present:
                self._forget(gone)

    def _arrivals(self) -> "list[Path]":
        if not self.folder.is_dir():
            return []
        found = []
        for path in sorted(self.folder.iterdir()):
            if _IGNORED.search(path.name):
                continue
            if path.is_dir() or path.suffix in (".pt", ".zip"):
                found.append(path)
        return found

    def _unpack_zips(self) -> None:
        """Turn a zipped version into its folder. Google Drive downloads folders as zips."""
        if not self.folder.is_dir():
            return
        for file in sorted(self.folder.glob("*.zip")):
            stamp = _stamp(file)
            since = self._waiting.get(file.name)
            if since is None or since[0] != stamp:
                self._waiting[file.name] = (stamp, time.monotonic())
                continue
            if time.monotonic() - since[1] < SETTLE_SECONDS:
                continue
            try:
                unpack_version(file, self.folder)
            except (OSError, zipfile.BadZipFile, VersionFileError) as error:
                known = isinstance(error, VersionFileError)
                self._zip_problems[file.name] = str(error) if known else (
                    "this zip couldn't be unpacked. Try unzipping it yourself"
                )
                continue  # listed as a problem by `_take_in`
            self._waiting.pop(file.name, None)
            self._zip_problems.pop(file.name, None)

    def _take_in(self, path: Path, stamp: tuple) -> dict:
        entry = {"stamp": stamp, "file": path.name, "state": "copying", "problem": None,
                 "version": None, "changes": [], "first_seen": None, "test": None}
        since = self._waiting.get(path.name)
        if since is None or since[0] != stamp:
            self._waiting[path.name] = since = (stamp, time.monotonic())
        settled = time.monotonic() - since[1] >= SETTLE_SECONDS
        if path.suffix == ".zip":
            if path.name in self._zip_problems:
                entry.update(state="problem", problem=self._zip_problems[path.name], name=path.name)
            return entry
        try:
            version = Version(path)
        except (VersionFileError, OSError) as error:
            if settled:
                entry.update(state="problem", problem=str(error), name=_name_from(path))
            return entry
        log = self._read_log()
        known = next((e for e in log if e["fingerprint"] == version.fingerprint), None)
        if known is None and not settled:
            return entry
        self._waiting.pop(path.name, None)
        if known is None:
            known = self._write_down(version, log)
        entry.update(
            version=version,
            changes=known["changes"],
            compared_with=known["compared_with"],
            first_seen=known["first_seen"],
            test=known.get("test"),
        )
        if known.get("test") or not self.test_players:
            entry["state"] = "ready"
        else:
            entry["state"] = "testing"
            self._queue.append(path.name)
            self._start_testing()
        return entry

    def _forget(self, name: str) -> None:
        entry = self._entries.pop(name, None)
        self._waiting.pop(name, None)
        self._zip_problems.pop(name, None)
        version = entry and entry["version"]
        if version is not None and not any(
            other["version"] is not None and other["version"].fingerprint == version.fingerprint
            for other in self._entries.values()
        ):
            self._drop_player(version.fingerprint)

    # -- the log -----------------------------------------------------------

    @property
    def _log_file(self) -> Path:
        return self.folder / LOG_NAME

    def _read_log(self) -> "list[dict]":
        try:
            log = json.loads(self._log_file.read_text(encoding="utf-8"))["versions"]
            return [entry for entry in log if entry.get("fingerprint")]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # Keep a damaged log for a person to look at, and start a new one.
            try:
                os.replace(self._log_file, self._log_file.with_suffix(".damaged.json"))
            except OSError:
                pass
            return []

    def _save_log(self, log: "list[dict]") -> None:
        draft = self._log_file.with_name(f".{LOG_NAME}.saving")
        try:
            draft.write_text(json.dumps({"versions": log}, indent=2) + "\n", encoding="utf-8")
            os.replace(draft, self._log_file)
        except OSError:
            pass  # the log is a convenience; versions still play without it

    def _write_down(self, version: Version, log: "list[dict]") -> dict:
        """Record a version the first time it is seen, with what changed since the last."""
        before_name, before = CURRENT_NAME, current_facts()
        if not version.same_model:
            for earlier in reversed(log):
                if not earlier["facts"].get("same_model_as_current"):
                    before_name, before = earlier["name"], earlier["facts"]
                    break
        replaced = next((e for e in reversed(log) if e["file"] == version.path.name), None)
        if replaced is not None:
            # The clearest comparison is with the one it took the place of.
            before_name, before = "the one it replaced", replaced["facts"]
        entry = {
            "fingerprint": version.fingerprint,
            "name": version.name,
            "file": version.path.name,
            "first_seen": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "compared_with": before_name,
            "changes": what_changed(version.facts, before, before_name),
            "facts": version.facts,
            "test": None,
        }
        if replaced is not None:
            entry["changes"].append(
                "It replaced an earlier one with the same file name. Games against that one "
                "keep their own score."
            )
        log.append(entry)
        self._save_log(log)
        return entry

    # -- testing -----------------------------------------------------------

    def _start_testing(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._test_all, name="test-versions", daemon=True)
            self._worker.start()

    def _test_all(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                name = self._queue.pop(0)
                entry = self._entries.get(name)
            if entry is None or entry["version"] is None:
                continue
            version = entry["version"]
            try:
                result, problem = test_play(self._player_for(version)), None
            except Exception as error:  # noqa: BLE001 - shown on the page
                result, problem = None, str(error) or type(error).__name__
            with self._lock:
                if self._entries.get(name) is not entry:
                    continue  # it was replaced while being tested
                if problem is not None:
                    entry.update(state="problem", problem=f"It failed its test game: {problem}")
                    self._drop_player(version.fingerprint)
                    continue
                entry.update(state="ready", test=result)
                log = self._read_log()
                for logged in log:
                    if logged["fingerprint"] == version.fingerprint:
                        logged["test"] = result
                self._save_log(log)

    def wait_until_ready(self, seconds: float = 120.0) -> None:
        """Look until nothing is copying or being tested. For tests and scripts."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.look()
            with self._lock:
                busy = any(e["state"] in ("copying", "testing") for e in self._entries.values())
            if not busy:
                return
            time.sleep(0.2)
        raise TimeoutError("a version was still being tested")

    # -- answers -----------------------------------------------------------

    def _entry_for(self, version_id: str) -> dict:
        with self._lock:
            for entry in self._entries.values():
                if entry["version"] is not None and entry["version"].id == version_id:
                    return entry
        self.look()
        with self._lock:
            for entry in self._entries.values():
                if entry["version"] is not None and entry["version"].id == version_id:
                    return entry
        raise VersionFileError("that version isn't in the ai_versions folder any more")

    def version(self, version_id: str) -> Version:
        return self._entry_for(version_id)["version"]

    def _player_for(self, version: Version) -> _VersionPlayer:
        with self._lock:
            player = self._players.get(version.fingerprint)
        if player is None:
            player = build_player(version)
            with self._lock:
                self._players[version.fingerprint] = player
        return player

    def player(self, version_id: str) -> _VersionPlayer:
        entry = self._entry_for(version_id)
        if entry["state"] == "problem":
            raise VersionFileError(f"{entry['version'].name} can't be played: {entry['problem']}")
        if entry["state"] != "ready":
            raise VersionFileError(f"{entry['version'].name} is still being tested; try again in a moment")
        return self._player_for(entry["version"])

    def _drop_player(self, fingerprint: str) -> None:
        """Let go of a player. One with its own program stops when no game needs it."""
        with self._lock:
            self._players.pop(fingerprint, None)

    def close(self) -> None:
        for fingerprint in list(self._players):
            helper = getattr(self._players[fingerprint], "helper", None)
            if helper is not None:
                helper.stop()
            self._drop_player(fingerprint)

    def list(self) -> "list[dict]":
        """Everything in the folder for the page, newest arrival first."""
        self.look()
        with self._lock:
            rows = []
            for entry in self._entries.values():
                version = entry["version"]
                row = {
                    "file": entry["file"],
                    "name": version.name if version else entry.get("name") or entry["file"],
                    "state": entry["state"],
                    "problem": entry["problem"],
                    "policy_id": version.id if version else None,
                    "fingerprint": version.fingerprint if version else None,
                }
                if version is not None:
                    row.update(
                        description=version.describe(),
                        made=str(version.about.get("made") or version.facts.get("saved") or ""),
                        said=_sentences(version.about.get("what_changed")),
                        changes=list(entry["changes"]),
                        compared_with=entry.get("compared_with"),
                        first_seen=entry["first_seen"],
                        warnings=version.warnings + _test_warnings(entry["test"], version),
                        test=entry["test"],
                        games_to_play=version.games_to_play,
                    )
                rows.append(row)
            return sorted(rows, key=lambda row: row.get("first_seen") or "9999", reverse=True)

    def setup_for(self, version_id: str, player: int, seed: int) -> dict:
        """The army a version brings to one game."""
        from .setup_sources import generate_setup, read_boards_file, setup_from_boards

        version = self.version(version_id)
        if version.boards_file is not None:
            return setup_from_boards(read_boards_file(version.boards_file), player, seed)
        return generate_setup(SETUP_SOURCE_FOR_BOARDS[version.boards], player, seed)


def unpack_version(file: Path, into: Path) -> Path:
    """Unpack one zipped version next to the zip, then put the zip away in `_unpacked/`."""
    with zipfile.ZipFile(file) as archive:
        names = [
            name for name in archive.namelist()
            if not name.startswith("__MACOSX/") and not name.endswith("/.DS_Store")
        ]
        for name in names:
            parts = Path(name).parts
            if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
                raise VersionFileError(f"{file.name} has an unsafe path in it ({name})")
        files = [name for name in names if not name.endswith("/")]
        if not files:
            raise VersionFileError(f"{file.name} is empty")
        tops = {Path(name).parts[0] for name in files}
        inside = len(tops) == 1 and all(len(Path(name).parts) > 1 for name in files)
        draft = into / f".unpacking_{file.stem}"
        shutil.rmtree(draft, ignore_errors=True)
        archive.extractall(draft, members=names)
    source = draft / tops.pop() if inside else draft
    target = into / (source.name if inside else file.stem)
    if target.exists():
        shutil.rmtree(draft, ignore_errors=True)
        raise VersionFileError(
            f"there's already something called {target.name} in ai_versions. Remove that one "
            "first, or rename the folder before zipping it"
        )
    os.replace(source, target)
    shutil.rmtree(draft, ignore_errors=True)
    done = into / "_unpacked"
    done.mkdir(exist_ok=True)
    os.replace(file, done / file.name)
    return target


#: The one folder the running game uses.
FOLDER = VersionFolder()


def is_version_id(policy_id: str) -> bool:
    return str(policy_id).startswith(ID_PREFIX)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _slug(path: Path) -> str:
    stem = path.stem if path.suffix == ".pt" else path.name
    base = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")[:40] or "unnamed"
    # Two names that look alike once cleaned up still get different ids.
    return f"{base}_{hashlib.sha256(path.name.encode()).hexdigest()[:4]}"


def _name_from(path: Path) -> str:
    stem = path.stem if path.suffix == ".pt" else path.name
    words = re.sub(r"[_\s]+", " ", stem).strip()
    return words[:1].upper() + words[1:] if words else path.name


def _number(about: dict, key: str, default, *, low, high):
    value = about.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise VersionFileError(f"{key} has to be a number from {low} to {high}")
    return value


def _sentences(value) -> "list[str]":
    if not value:
        return []
    items = value if isinstance(value, list) else [value]
    return [str(item).strip()[:300] for item in items if str(item).strip()][:12]


def _stamp(path: Path) -> tuple:
    """Names, sizes and times of everything that matters. Changes when anything does."""
    if path.is_file():
        status = path.stat()
        return ((path.name, status.st_size, status.st_mtime_ns),)
    rows = []
    for root, folders, files in os.walk(path):
        folders[:] = sorted(f for f in folders if f != "__pycache__" and not f.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            file = Path(root) / name
            try:
                status = file.stat()
            except OSError:
                continue
            rows.append((str(file.relative_to(path)), status.st_size, status.st_mtime_ns))
    return tuple(rows)


def _digest(files: "list[Path]", relative_to: "Path | None" = None) -> str:
    total = hashlib.sha256()
    for file in files:
        name = str(file.relative_to(relative_to)) if relative_to else file.name
        total.update(name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
    return total.hexdigest()[:24]


def _weights_digest(payload: dict) -> str:
    """The same code for the same weights, whatever file they are saved in."""
    from stratego.model.checkpoint import state_dict_digest

    return state_dict_digest(payload["state_dict"])[:24]


def _short(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def _count(number: "int | None") -> str:
    if not number:
        return "?"
    return f"{number / 1e6:.1f} million" if number >= 1e6 else f"{round(number / 1000):,} thousand"


def _day(text: str) -> str:
    try:
        day = datetime.date.fromisoformat(text)
    except ValueError:
        return text
    return f"{day:%b} {day.day}, {day.year}"


def _test_warnings(test: "dict | None", version: Version) -> "list[str]":
    if not test:
        return []
    warnings = []
    if test["games"] and test["wins"] < test["games"] - 1:
        warnings.append(
            f"It won only {test['wins']} of {test['games']} quick games against random moves. "
            "Something may be wrong with the file or its settings."
        )
    if "ran out of time" in test["problems"]:
        warnings.append(
            "Its look-ahead didn't finish in time on this computer, so it played its first "
            "instinct instead."
        )
    warnings.extend(p for p in test["problems"] if p != "ran out of time")
    return warnings


__all__ = [
    "CURRENT_ID",
    "CURRENT_NAME",
    "EXAM_GAMES",
    "FOLDER",
    "PLAYER_NAMES",
    "STARTING_LINE_GAMES",
    "Version",
    "VersionFileError",
    "VersionFolder",
    "current_facts",
    "current_fingerprint",
    "is_version_id",
    "test_play",
    "what_changed",
]
