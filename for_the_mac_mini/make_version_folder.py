"""Packs a trained model into one file Brandon can drop into his laptop game.

    python make_version_folder.py path/to/model.pt \\
        --name "Step 3, night 1" \\
        --changed "Played itself for 10 hours." \\
        --changed "Its flag is always walled in." \\
        --boards walled_in

Give it the same model file the exam scored. It makes `<name>/` and
`<name>.zip` in `versions_for_laptop/`. The zip is what goes to the laptop.

The folder holds the model, a copy of the code it was trained with, and
`about.json`. Because it brings its own code, a new network, new inputs or a new
look-ahead work on the laptop without changing anything there.

Before it finishes, it runs the packed folder the way the laptop does: in a
separate program, with only the packed code, for four quick games against random
moves and a real move for each color. It stops with the reason if anything is
wrong, including a model and code that disagree about the bomb fix.

Keep `ai_player.py` next to this file. It is the laptop's own player, so this
tests the real thing.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAYER = next(
    (file for file in (HERE / "ai_player.py", HERE.parent / "ai_player.py") if file.is_file()), None
)

#: Labels model files carry for how their inputs were made. The second one is
#: for models trained after the bomb fix.
BOMB_HINT_BY_LABEL = {"observation_v2_1_127ch": "old", "observation_v2_2_127ch": "fixed"}

BOARDS = ("library", "walled_in", "random", "random_walled_in")

#: Quick games against random moves. A working model wins nearly all of them.
QUICK_GAMES = 4

#: The rules his counted games use.
RULES = {
    "rules_version": "stratego_project_v2",
    "first_player": 0,
    "battleless_move_limit": 200,
    "absolute_move_limit": 4000,
    "context": "evaluation",
}


class CantPack(SystemExit):
    def __init__(self, why: str) -> None:
        super().__init__(f"\nNot packed: {why}\n")


# ---------------------------------------------------------------------------
# The pieces of the folder
# ---------------------------------------------------------------------------


def find_code(given: "str | None") -> Path:
    """The folder that holds `stratego/`."""
    places = [Path(given)] if given else [Path.cwd(), *HERE.parents]
    for place in places:
        if (place / "stratego" / "__init__.py").is_file():
            return place.resolve()
    raise CantPack("I can't find the stratego/ folder. Say where with --code")


def read_model(file: Path) -> dict:
    """Only the playable model, without the optimizer and other training baggage."""
    import torch

    try:
        payload = torch.load(file, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise CantPack(f"{file} isn't there") from None
    except Exception as error:
        raise CantPack(
            f"{file.name} can't be read safely ({type(error).__name__}). Use the exported model "
            "the exam scored, not the raw training file"
        ) from error
    if isinstance(payload, dict) and "state_dict" not in payload:
        for key in ("model", "model_state"):
            inner = payload.get(key)
            if isinstance(inner, dict) and "state_dict" in inner:
                payload = inner
                break
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise CantPack(
            f"{file.name} has no playable model in it. Phase 16 and 17 training files need "
            "exporting first (export_evaluation_weights)"
        )
    payload = dict(payload)
    for baggage in ("optimizer_state", "ema_state", "training_metrics"):
        if baggage in payload:
            payload[baggage] = None
    return payload


def copy_code(code: Path, into: Path) -> int:
    """Every Python file of the `stratego` package. Data files aren't needed to play."""
    count = 0
    for file in sorted((code / "stratego").rglob("*.py")):
        target = into / "code" / file.relative_to(code)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        count += 1
    return count


def check_boards(file: Path) -> None:
    try:
        boards = json.loads(file.read_text(encoding="utf-8"))
        assert isinstance(boards, list) and boards
        assert all(len(board) == 40 and sorted(board) == sorted(boards[0]) for board in boards)
    except (OSError, ValueError, AssertionError, TypeError):
        raise CantPack(
            f"{file} has to be a list of setups, each a list of 40 piece numbers, back row first"
        ) from None


# ---------------------------------------------------------------------------
# Trying it out the way the laptop does
# ---------------------------------------------------------------------------


class PackedPlayer:
    """The laptop's helper program, running only the code in the packed folder."""

    def __init__(self, folder: Path, look_ahead, varied_moves: float, varied_within=None) -> None:
        settings = {
            "model": "model.pt", "look_ahead": look_ahead,
            "varied_moves": varied_moves, "varied_within": varied_within, "device": "cpu",
        }
        environment = dict(os.environ, PYTHONPATH=str(folder / "code"))
        self.program = subprocess.Popen(
            [sys.executable, "-u", str(PLAYER), "--folder", str(folder),
             "--settings", json.dumps(settings)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env=environment, cwd=str(folder),
        )
        self.answers: "queue.Queue[str | None]" = queue.Queue()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for line in self.program.stdout:
            self.answers.put(line)
        self.answers.put(None)

    def ask(self, question: dict, seconds: float = 180.0) -> dict:
        self.program.stdin.write(json.dumps(question) + "\n")
        self.program.stdin.flush()
        try:
            line = self.answers.get(timeout=seconds)
        except queue.Empty:
            raise CantPack(f"the packed player didn't answer within {seconds:.0f} seconds") from None
        if line is None:
            raise CantPack("the packed player stopped (see the lines above)")
        answer = json.loads(line)
        if not answer.get("ok"):
            raise CantPack(f"the packed player failed: {answer.get('error')}")
        return answer

    def close(self) -> None:
        self.program.stdin.close()
        self.program.wait(timeout=20)


def try_it(folder: Path, look_ahead, varied_moves: float, expected: str, varied_within=None) -> dict:
    """Load it, check its bomb notes, play a few quick games and two real moves."""
    # The referee uses the packed code too, so nothing outside the folder is involved.
    sys.path.insert(0, str(folder / "code"))
    from stratego.engine.constants import BOMB, FLAG, SETUP_SQUARES, RulesConfig
    from stratego.engine.legal_moves import legal_actions
    from stratego.engine.setup import random_setup
    from stratego.engine.state import create_game
    from stratego.engine.transition import apply_action

    sys.path.insert(0, str(PLAYER.parent))
    import ai_player

    rules: RulesConfig = ai_player.rules_from_description(RULES)
    player = PackedPlayer(folder, look_ahead, varied_moves, varied_within)
    try:
        facts = player.ask({"ask": "load", "rules": RULES})["facts"]
        writes = facts.get("bomb_hint")
        if writes is not None and writes != expected:
            raise CantPack(
                "the model was trained after the bomb fix, but this code doesn't have the fix"
                if writes == "old" else
                "this code has the bomb fix, but the model is labelled as trained before it. If it "
                "was trained with this code, add --bomb-hint fixed. If not, add --no-code"
            )

        def sensible_setup(draws, side: int):
            """Random, but with the flag in the back row and no bombs in the front row.

            On fully random setups even the current model lost 14 of 120 games to
            random moves, nearly all with its flag starting in the front row.
            """
            back, front = (0, 3) if side == 0 else (9, 6)
            while True:
                setup = random_setup(draws, side)
                rows = [int(square) // 10 for square in SETUP_SQUARES[side]]
                if all(row == back for piece, row in zip(setup, rows) if piece == FLAG) and not any(
                    row == front for piece, row in zip(setup, rows) if piece == BOMB
                ):
                    return setup

        def game(seed: int):
            draws = random.Random(seed)
            red, blue = sensible_setup(draws, 0), sensible_setup(draws, 1)
            name = f"packing{seed}"
            state = create_game(red, blue, rules=rules, game_id=name)
            described = {"game_id": name, "red_setup": list(map(int, red)),
                         "blue_setup": list(map(int, blue)), "rules": RULES}
            return draws, state, described

        def move(state, described, quick: bool) -> dict:
            answer = player.ask({"ask": "move", "quick": quick,
                                 "game": dict(described, actions=[int(a) for a in state.action_history])})
            if answer["action"] not in legal_actions(state):
                raise CantPack(f"it chose a move that isn't legal ({answer['action']})")
            return answer

        wins = 0
        for number in range(QUICK_GAMES):
            side = number % 2
            draws, state, described = game(number)
            while not state.terminal and state.total_moves < 1500:
                mine = state.acting_player == side
                action = (move(state, described, True)["action"] if mine
                          else draws.choice(legal_actions(state)))
                apply_action(state, action)
            wins += bool(state.terminal and state.winner == side)

        slowest, problems = 0.0, []
        for side in (0, 1):
            draws, state, described = game(10 + side)
            if side:
                apply_action(state, draws.choice(legal_actions(state)))
            answer = move(state, described, False)
            slowest = max(slowest, float(answer["seconds"]))
            if answer.get("problem"):
                problems.append(answer["problem"])
    finally:
        player.close()
    return {"wins": wins, "seconds": slowest, "problems": problems, "facts": facts}


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def pack(arguments: argparse.Namespace) -> Path:
    if PLAYER is None:
        raise CantPack("ai_player.py has to be in the same folder as this script")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", arguments.name).strip("_").lower()
    if not slug:
        raise CantPack("the name needs at least one letter or number")
    out = Path(arguments.to).resolve()
    folder, archive = out / slug, out / f"{slug}.zip"
    if folder.exists() or archive.exists():
        raise CantPack(f"there's already a version called {slug} in {out}. Pick another name")

    model = read_model(Path(arguments.model))
    label = model.get("observation_version")
    hint = arguments.bomb_hint or BOMB_HINT_BY_LABEL.get(label)
    if hint is None:
        raise CantPack(f"I don't know the input label {label}. Say --bomb-hint fixed or old")
    look_ahead = arguments.look_ahead
    if look_ahead.lstrip().startswith("{"):
        look_ahead = json.loads(look_ahead)

    draft = out / f".{slug}.packing"
    shutil.rmtree(draft, ignore_errors=True)
    draft.mkdir(parents=True)
    try:
        import torch

        torch.save(model, draft / "model.pt")
        about = {
            "name": arguments.name,
            "made": datetime.date.today().isoformat(),
            "what_changed": arguments.changed,
            "look_ahead": look_ahead,
            "varied_moves": arguments.varied_moves,
            "bomb_hint": hint,
            "games_to_play": arguments.games,
        }
        if arguments.varied_within is not None:
            about["varied_within"] = arguments.varied_within
        if arguments.boards in BOARDS:
            about["boards"] = arguments.boards
        else:
            boards = Path(arguments.boards)
            check_boards(boards)
            shutil.copyfile(boards, draft / "boards.json")
            about["boards"] = "boards.json"
        (draft / "about.json").write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")

        files = copy_code(find_code(arguments.code), draft)
        try:
            result = try_it(draft, look_ahead, arguments.varied_moves, hint, arguments.varied_within)
        except CantPack as problem:
            if not arguments.no_code:
                raise
            # It won't use this code, so not fitting it is no reason to stop.
            # The laptop tries every version again when it arrives.
            result = {"untested": str(problem).strip().removeprefix("Not packed: ")}
        if arguments.no_code:
            shutil.rmtree(draft / "code")
            files = 0
        for leftover in list(draft.rglob("__pycache__")):
            shutil.rmtree(leftover, ignore_errors=True)
        os.replace(draft, folder)
    finally:
        shutil.rmtree(draft, ignore_errors=True)

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as packed:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                packed.write(file, Path(slug) / file.relative_to(folder))

    print(f"\nPacked {arguments.name}")
    print(f"  file to drop in   {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    print(f"  its own code      {f'{files} files' if files else 'none, it uses the laptop game'}")
    print(f"  bomb notes        {hint}")
    if "untested" in result:
        print(f"  not tried here    {result['untested']}")
        print("                    The laptop will test it when it's dropped in")
        return archive
    print(f"  quick games       won {result['wins']} of {QUICK_GAMES} against random moves")
    print(f"  slowest move      {result['seconds']:.1f} s on this computer")
    for problem in result["problems"]:
        print(f"  careful           look-ahead: {problem}")
    if result["wins"] < QUICK_GAMES - 1:
        print("  careful           a working model wins nearly all of its quick games. Check this one")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pack a trained model for Brandon's laptop game.",
        epilog="See the top of this file for an example.",
    )
    parser.add_argument("model", help="the model file the exam scored (.pt)")
    parser.add_argument("--name", required=True, help='what he sees, like "Step 3, night 1"')
    parser.add_argument("--changed", action="append", required=True, metavar="SENTENCE",
                        help="what changed, in plain words. Repeat it for more than one")
    parser.add_argument("--look-ahead", default="normal",
                        help='none, normal, strong, or like \'{"boards": 16, "moves": 6, "seconds": 3}\'')
    parser.add_argument("--varied-moves", type=float, default=0.0,
                        help="0 always plays its favorite move, 0.05 picks another about 1 time "
                             "in 6, 0.1 about 1 in 3. Same scale as Phase 16's tau")
    parser.add_argument("--varied-within", type=float,
                        help="with --varied-moves, only choose among moves rated at most this far "
                             "below the best. 0.1 rules out clear mistakes")
    parser.add_argument("--boards", default="library",
                        help=f"{', '.join(BOARDS)}, or a .json file of setups")
    parser.add_argument("--games", type=int, default=20, help="counted games he should play")
    parser.add_argument("--bomb-hint", choices=("fixed", "old"),
                        help="only if the model's label is wrong about it")
    parser.add_argument("--no-code", action="store_true",
                        help="leave the code out and let the laptop's own engine play it")
    parser.add_argument("--code", help="the folder that holds stratego/")
    parser.add_argument("--to", default="versions_for_laptop", help="where to put it")
    pack(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
