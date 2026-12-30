"""Runs an AI version that brings its own code, outside the game.

`ai_player.py` is started as a separate program that finds the version's own
`stratego` package first. The two talk in lines of JSON. If the helper crashes
or hangs, it is restarted and asked once more, with the whole game so far, so a
hiccup doesn't cost a game.

Only drop in folders that came from your own Mac mini: their code runs on this
computer with your permissions, like any program you start.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from stratego.engine.constants import EVALUATION_RULES_V2

from . import ENGINE_ROOT
from .opponents import describe_rules

HELPER = Path(__file__).resolve().parent / "ai_player.py"

#: Loading can be slow the first time, because PyTorch has to start up.
LOAD_SECONDS = 180.0
#: Extra time for one move on top of the look-ahead's own limit.
MOVE_MARGIN_SECONDS = 45.0


class OwnCodeError(RuntimeError):
    """The version's own code failed, with the last thing it said."""


def code_root(folder: Path) -> "Path | None":
    """The folder that holds the version's own `stratego` package, if it has one."""
    for place in (folder / "code", folder):
        if (place / "stratego" / "__init__.py").is_file():
            return place
    return None


def _cant_load(error: str) -> str:
    kind, _, detail = error.partition(": ")
    if kind == "CheckpointCompatibilityError":
        return f"the model file doesn't fit the code in its folder ({detail})"
    return f"this version's own code couldn't load it: {error}"


class HelperProgram:
    """One running helper. Questions go in one at a time.

    It keeps running for as long as a game is using it, even if its folder is
    replaced meanwhile, so a game is always finished against the AI it started
    with. `still_same` says whether the folder still holds that AI; without
    that, a helper that crashed could come back as a different one.
    """

    def __init__(self, folder: Path, settings: dict, still_same=None) -> None:
        self.folder = folder
        self.settings = settings
        self._still_same = still_same or (lambda: True)
        self._started_before = False
        self.move_seconds = MOVE_MARGIN_SECONDS + float(
            (settings.get("look_ahead") or {}).get("seconds", 0)
            if isinstance(settings.get("look_ahead"), dict)
            else 5.0
        )
        self._lock = threading.RLock()
        self._program: "subprocess.Popen | None" = None
        self._answers: "queue.Queue[str | None]" = queue.Queue()
        self._said: "collections.deque[str]" = collections.deque(maxlen=12)
        self._count = 0

    # -- the program -------------------------------------------------------

    def _start(self) -> None:
        self.stop()
        environment = dict(os.environ)
        paths = [str(code_root(self.folder) or ENGINE_ROOT)]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        self._answers = queue.Queue()
        self._said.clear()
        self._program = subprocess.Popen(
            [
                sys.executable, "-u", str(HELPER),
                "--folder", str(self.folder),
                "--settings", json.dumps(self.settings),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=environment,
            cwd=str(self.folder),
        )
        threading.Thread(
            target=self._listen, args=(self._program.stdout, self._answers), daemon=True
        ).start()
        threading.Thread(
            target=self._remember, args=(self._program.stderr, self._said), daemon=True
        ).start()

    @staticmethod
    def _listen(stream, answers) -> None:
        for line in stream:
            answers.put(line)
        answers.put(None)

    @staticmethod
    def _remember(stream, said) -> None:
        for line in stream:
            if line.strip():
                said.append(line.strip())

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:  # noqa: BLE001 - Python is shutting down
            pass

    def stop(self) -> None:
        with self._lock:
            program, self._program = self._program, None
            if program is None:
                return
            for stream in (program.stdin, program.stdout, program.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
            if program.poll() is None:
                program.kill()
            program.wait(timeout=10)

    # -- questions ---------------------------------------------------------

    def _ask_once(self, question: dict, seconds: float) -> dict:
        self._count += 1
        number = self._count
        try:
            self._program.stdin.write(json.dumps(dict(question, id=number)) + "\n")
            self._program.stdin.flush()
        except (OSError, ValueError) as error:
            raise OwnCodeError(self._why("stopped")) from error
        while True:
            try:
                line = self._answers.get(timeout=seconds)
            except queue.Empty:
                raise OwnCodeError(self._why(f"didn't answer within {seconds:.0f} seconds")) from None
            if line is None:
                raise OwnCodeError(self._why("stopped"))
            answer = json.loads(line)
            if answer.get("id") == number:
                return answer

    def _why(self, what: str) -> str:
        last = self._said[-1] if self._said else ""
        return f"this version's own code {what}" + (f" ({last})" if last else "")

    def load(self) -> dict:
        """Start the helper and load the model. Returns what it says about itself."""
        with self._lock:
            if self._started_before and not self._still_same():
                raise OwnCodeError(
                    "its files were changed or removed after this game started, and its "
                    "own code has stopped, so this game can't go on"
                )
            self._start()
            try:
                answer = self._ask_once(
                    {"ask": "load", "rules": describe_rules(EVALUATION_RULES_V2)}, LOAD_SECONDS
                )
            except OwnCodeError:
                self.stop()
                raise
            if not answer.get("ok"):
                self.stop()
                raise OwnCodeError(_cant_load(str(answer.get("error"))))
            self._started_before = True
            return dict(answer.get("facts") or {})

    def move(self, game: dict, *, quick: bool = False) -> dict:
        """One move. Restarts the helper and asks once more if it fails."""
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._program is None or self._program.poll() is not None:
                        self.load()
                    answer = self._ask_once(
                        {"ask": "move", "game": game, "quick": quick}, self.move_seconds
                    )
                    if answer.get("ok"):
                        return answer
                    raise OwnCodeError(f"this version's own code failed: {answer.get('error')}")
                except OwnCodeError:
                    self.stop()
                    if attempt == 2:
                        raise
        raise AssertionError("unreachable")  # pragma: no cover
