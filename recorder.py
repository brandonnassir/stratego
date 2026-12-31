"""Saves every finished game against the AI, by itself.

- One file per game in `my_games/`, written the moment the game ends.
- A game that wasn't finished is never written. There is nothing to clean up.
- Before saving, the game is replayed from its setups and moves. If the replay
  doesn't end the same way, the game isn't saved and the screen says so.
- The score is always worked out from the files, so there is no second copy of
  it that could disagree.

A saved game counts toward the score when it was a fair test: standard rules, no
take-backs, played on this computer, and not marked as practice. Everything else
is saved too, with the reason it doesn't count.

The files follow the format Phase 16 set up for these games
(`phase16_operator_game_v1`, one JSON object per file), with extra fields added,
so the project's own reader understands them.

Brandon's rule for these games: they score the AI. They are never training data.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import shutil
import threading
from pathlib import Path

from stratego.engine.constants import PIECES_PER_PLAYER, PLAYER_NAMES
from stratego.setups.identity import deorient_setup

from . import WEBAPP_VERSION
from .ai_player import Board
from .opponents import describe_rules

GAMES_FOLDER = Path(__file__).resolve().parent / "my_games"

#: The record format. Defined by the project's `evaluation/phase16/operator_log.py`.
SCHEMA = "phase16_operator_game_v1"
USE = "scoring only, never training"

#: The finish line from the plan: over 20 counted games, Brandon wins at most 2.
GOAL_GAMES = 20
GOAL_YOUR_WINS = 2

#: The project's folder in Google Drive, when Drive is set up on this computer.
#: Games are copied there so the Mac mini can read them.
DRIVE_PATTERN = "~/Library/CloudStorage/GoogleDrive-*/My Drive/working_folder/research_projects/stratego"

_FILE_NAME = re.compile(r"^game_(\d{4,})_.*\.json$")


class SaveError(RuntimeError):
    """A finished game couldn't be saved, with the reason."""


def _utc(moment: datetime.datetime) -> str:
    return moment.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()


# ---------------------------------------------------------------------------
# One game's record
# ---------------------------------------------------------------------------


def reasons_not_to_count(
    *, kind: str, standard_rules: bool, takebacks: int, practice: bool, this_computer: bool
) -> "list[str]":
    """Why a finished game isn't part of the score. Empty when it is."""
    reasons = []
    if kind == "bot":
        reasons.append("it was against a rule-based bot")
    if practice:
        reasons.append("you marked it as practice")
    if takebacks:
        reasons.append("you took back a move" if takebacks == 1 else f"you took back {takebacks} moves")
    if not standard_rules:
        reasons.append("it used the old rules")
    if not this_computer:
        reasons.append("it was played from another device")
    return reasons


def _setup_entry(setup: "list[int]", player: int, provenance: dict) -> dict:
    return {
        # Back row first, the way the setup library stores armies.
        "canonical": [int(piece) for piece in deorient_setup(setup, player)],
        "source": provenance.get("source"),
        "family_key": provenance.get("family_id"),
        "base_setup_id": provenance.get("base_setup_id"),
        # The order the engine deals them in, for replaying.
        "engine_order": [int(piece) for piece in setup],
        "label": provenance.get("label"),
    }


def build_record(session) -> dict:
    """Everything worth keeping about one finished game."""
    state = session.state
    if not state.terminal:
        raise SaveError("the game isn't finished")
    human = PLAYER_NAMES[session.human_player]
    machine = PLAYER_NAMES[session.opponent_player]
    winner = None if state.winner is None else PLAYER_NAMES[state.winner]
    who = session.who
    reasons = reasons_not_to_count(
        kind=who["kind"],
        standard_rules=session.standard_rules,
        takebacks=session.takebacks,
        practice=session.practice,
        this_computer=session.this_computer,
    )
    seconds = {human: list(session.your_seconds), machine: list(session.ai_seconds)}
    return {
        "schema": SCHEMA,
        "saved_by": WEBAPP_VERSION,
        "use": USE,
        "game_id": session.game_id,
        "started_utc": _utc(session.started),
        "finished_utc": _utc(now()),
        "script": "webapp2/server.py",
        "seats": {human: "human", machine: who["name"]},
        "operator_color": human,
        "you": "drew" if winner is None else "won" if winner == human else "lost",
        "counts": not reasons,
        "why_not": reasons,
        "takebacks": session.takebacks,
        "ai_version": who,
        "ai_thinking": session.opponent.report(),
        "rules": state.rules.rules_version,
        "rules_detail": describe_rules(state.rules),
        "setups": {
            PLAYER_NAMES[player]: _setup_entry(
                session.setups[player], player, session.setup_origin[player]
            )
            for player in (0, 1)
        },
        "actions": [int(action) for action in state.action_history],
        "move_seconds": seconds,
        "result": {
            "result": "draw" if winner is None else f"{winner}_win",
            "winner": winner,
            "terminal_reason": state.terminal_reason,
            "plies": state.total_moves,
        },
        "ply_count": state.total_moves,
        "notes": None,
    }


def replays_correctly(record: dict, rules) -> bool:
    """Whether the setups and moves in a record lead to the ending it claims."""
    setups = record["setups"]
    if any(len(setups[side]["engine_order"]) != PIECES_PER_PLAYER for side in ("red", "blue")):
        return False
    board = Board(
        setups["red"]["engine_order"], setups["blue"]["engine_order"], rules, record["game_id"]
    )
    try:
        final = board.after(record["actions"])
    except Exception:  # noqa: BLE001 - any failure means the record is wrong
        return False
    winner = None if final.winner is None else PLAYER_NAMES[final.winner]
    return (
        final.terminal
        and winner == record["result"]["winner"]
        and final.terminal_reason == record["result"]["terminal_reason"]
        and final.total_moves == record["result"]["plies"]
    )


# ---------------------------------------------------------------------------
# The folder of games
# ---------------------------------------------------------------------------


class GameFolder:
    """`my_games/`: writes finished games, and reads them back for the score."""

    def __init__(self, folder: "Path | None" = None, drive_pattern: str = DRIVE_PATTERN) -> None:
        self.folder = Path(folder) if folder is not None else GAMES_FOLDER
        self._lock = threading.RLock()
        self._read: "dict[Path, tuple]" = {}
        self.drive = DriveCopy(self.folder, drive_pattern)

    # -- saving ------------------------------------------------------------

    def save(self, session) -> dict:
        """Save one finished game. Returns what the screen should say about it."""
        record = build_record(session)
        if not replays_correctly(record, session.state.rules):
            raise SaveError("the saved moves don't replay to the same ending")
        with self._lock:
            same_version = [
                game
                for game in self.games()
                if game["counts"] and game["fingerprint"] == record["ai_version"]["fingerprint"]
            ]
            record["series"] = record["ai_version"]["series"]
            record["game_index"] = len(same_version) + 1 if record["counts"] else None
            number, path = self._write(record)
        self.drive.start()
        return {
            "saved": True,
            "number": number,
            "file": path.name,
            "counts": record["counts"],
            "why_not": record["why_not"],
            "score": self.score_of(record["ai_version"]["fingerprint"]),
        }

    def _write(self, record: dict) -> "tuple[int, Path]":
        """Write the file complete or not at all, under the next free number."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            day = now().strftime("%Y-%m-%d")
            number = self._last_number() + 1
            while True:
                record["game_number"] = number
                path = self.folder / f"game_{number:04d}_{day}_you_{record['you']}.json"
                draft = self.folder / f".{path.name}.saving"
                with open(draft, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                if self._number_taken(number):  # another copy of the game got there first
                    draft.unlink()
                    number += 1
                    continue
                os.replace(draft, path)
                break
            if json.loads(path.read_text(encoding="utf-8")) != record:
                path.unlink(missing_ok=True)  # or trying again would leave two
                raise SaveError(f"{path.name} doesn't read back the way it was written")
            return number, path
        except OSError as error:
            raise SaveError(f"couldn't write to {self.folder} ({error.strerror or error})") from error

    def _numbers(self) -> "list[int]":
        if not self.folder.is_dir():
            return []
        found = (_FILE_NAME.match(entry.name) for entry in self.folder.iterdir())
        return [int(match.group(1)) for match in found if match]

    def _last_number(self) -> int:
        return max(self._numbers(), default=0)

    def _number_taken(self, number: int) -> bool:
        return number in self._numbers()

    # -- reading -----------------------------------------------------------

    def games(self) -> "list[dict]":
        """Every saved game, oldest first, in the few fields the screens need."""
        with self._lock:
            if not self.folder.is_dir():
                return []
            rows = []
            kept = {}
            for path in sorted(self.folder.glob("game_*.json")):
                match = _FILE_NAME.match(path.name)
                if not match:
                    continue
                try:
                    status = path.stat()
                    stamp = (status.st_mtime_ns, status.st_size)
                    known = self._read.get(path)
                    row = known[1] if known and known[0] == stamp else self._row(path)
                    kept[path] = (stamp, row)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    row = {
                        "number": int(match.group(1)),
                        "file": path.name,
                        "unreadable": f"{type(error).__name__}: {error}",
                        "counts": False,
                        "fingerprint": None,
                    }
                rows.append(row)
            self._read = kept
            return sorted(rows, key=lambda row: row["number"])

    @staticmethod
    def _row(path: Path) -> dict:
        record = json.loads(path.read_text(encoding="utf-8"))
        version = record["ai_version"]
        return {
            "number": int(record["game_number"]),
            "file": path.name,
            "finished_utc": record["finished_utc"],
            "you": record["you"],
            "color": record["operator_color"],
            "ending": record["result"]["terminal_reason"],
            "moves": int(record["result"]["plies"]),
            "counts": bool(record["counts"]),
            "why_not": list(record["why_not"]),
            "name": version["name"],
            "fingerprint": version["fingerprint"],
            "kind": version["kind"],
            "series": version.get("series"),
            "games_to_play": version.get("games_to_play") or GOAL_GAMES,
        }

    # -- the score ---------------------------------------------------------

    def total(self) -> dict:
        """Every finished game in the folder, whoever it was against, counted or not."""
        games = [game for game in self.games() if "you" in game]
        results = [game["you"] for game in games]
        return {
            "games": len(games),
            "you": results.count("won"),
            "ai": results.count("lost"),
            "draws": results.count("drew"),
        }

    def score_of(self, fingerprint: str, games: "list[dict] | None" = None) -> dict:
        """Wins, losses and draws of the games that count against one version."""
        games = self.games() if games is None else games
        mine = [game for game in games if game["fingerprint"] == fingerprint]
        counted = [game for game in mine if game["counts"]]
        results = [game["you"] for game in counted]
        red = sum(game["color"] == "red" for game in counted)
        score = {
            "counted": len(counted),
            "you": results.count("won"),
            "ai": results.count("lost"),
            "draws": results.count("drew"),
            "as_red": red,
            "as_blue": len(counted) - red,
            "not_counted": len(mine) - len(counted),
            # The color that keeps red and blue even. Red goes first.
            "next_color": "blue" if red > len(counted) - red else "red",
        }
        score["ai_score"] = (
            round(100 * (score["ai"] + score["draws"] / 2) / len(counted)) if counted else None
        )
        return score

    def scoreboard(self) -> "list[dict]":
        """One line per AI version that has at least one saved game, newest first."""
        games = self.games()
        lines: "dict[str, dict]" = {}
        for game in games:
            if game.get("kind") in (None, "bot"):
                continue
            # Later games win, so a renamed version shows its latest name.
            lines[game["fingerprint"]] = {
                "fingerprint": game["fingerprint"],
                "name": game["name"],
                "series": game["series"],
                "games_to_play": game["games_to_play"],
                "last_played": game["finished_utc"],
            }
        board = []
        for fingerprint, line in lines.items():
            target = line["games_to_play"]
            line.update(self.score_of(fingerprint, games))
            line["verdict"] = verdict(line, self._first_counted(games, fingerprint, target))
            board.append(line)
        return sorted(board, key=lambda line: line["last_played"], reverse=True)

    @staticmethod
    def _first_counted(games: "list[dict]", fingerprint: str, target: int) -> "list[dict]":
        counted = [game for game in games if game["counts"] and game["fingerprint"] == fingerprint]
        return counted[:target]


def verdict(line: dict, first: "list[dict]") -> str:
    """Where a version stands, in one plain sentence."""
    target = line["games_to_play"]
    left = target - len(first)
    if left > 0:
        return f"{left} more {'game' if left == 1 else 'games'} to go"
    wins = sum(game["you"] == "won" for game in first)
    won = f"You won {wins} of the first {target}"
    if line["series"] == "starting line":
        return f"{won}. That's the starting line."
    if target >= GOAL_GAMES:
        reached = wins <= GOAL_YOUR_WINS
        return f"{won}. " + ("Goal reached!" if reached else f"The goal is {GOAL_YOUR_WINS} or fewer.")
    return f"{won}."


# ---------------------------------------------------------------------------
# The copy in Google Drive
# ---------------------------------------------------------------------------


class DriveCopy:
    """Copies saved games into the project's Google Drive folder, if there is one.

    It runs in the background and never holds up a game: the files in
    `my_games/` are the real ones, and anything missed is copied next time.
    """

    def __init__(self, source: Path, pattern: str) -> None:
        self.source = source
        self.pattern = pattern
        self._lock = threading.Lock()
        self._worker: "threading.Thread | None" = None
        self._again = False
        self._status = {"found": False, "copied": 0, "waiting": 0, "problem": None, "folder": None}

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                self._again = True
                return
            self._worker = threading.Thread(target=self._run, name="copy-to-drive", daemon=True)
            self._worker.start()

    def wait(self, timeout: float = 10.0) -> None:
        worker = self._worker
        if worker is not None:
            worker.join(timeout)

    def _run(self) -> None:
        while True:
            status = self._copy_missing()
            with self._lock:
                self._status = status
                if not self._again:
                    return
                self._again = False

    def _copy_missing(self) -> dict:
        status = {"found": False, "copied": 0, "waiting": 0, "problem": None, "folder": None}
        try:
            places = sorted(glob.glob(os.path.expanduser(self.pattern)))
            if not places:
                return status
            target = Path(places[0]) / "my_games"
            status.update(found=True, folder=str(target))
            games = sorted(self.source.glob("game_*.json")) if self.source.is_dir() else []
            if games:
                target.mkdir(exist_ok=True)
            for game in games:
                copy = target / game.name
                if copy.is_file() and copy.stat().st_size == game.stat().st_size:
                    status["copied"] += 1
                    continue
                draft = target / f".{game.name}.copying"
                shutil.copyfile(game, draft)
                os.replace(draft, copy)
                status["copied"] += 1
        except OSError as error:
            status["problem"] = f"{error.strerror or error}"
        if status["found"]:
            total = len(list(self.source.glob("game_*.json"))) if self.source.is_dir() else 0
            status["waiting"] = max(0, total - status["copied"])
        return status
