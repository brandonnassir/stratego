"""Shared pieces for the game's tests.

Run from the folder above this package:

    .venv/bin/python -m pytest webapp2/tests -q

Nothing here writes into `my_games/` or `ai_versions/`; every test gets its own
temporary folder.
"""

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import webapp2  # noqa: E402,F401 - puts the game's own engine on the path

from stratego.engine.actions import decode_action  # noqa: E402
from stratego.engine.constants import EVALUATION_RULES, EVALUATION_RULES_V2  # noqa: E402
from stratego.engine.legal_moves import legal_actions  # noqa: E402
from stratego.engine.setup import random_setup  # noqa: E402
from stratego.evaluation.registry import build_policy  # noqa: E402

from webapp2.recorder import GameFolder  # noqa: E402
from webapp2.session import GameSession  # noqa: E402

SNAPSHOTS = ROOT / "webapp2" / "models" / "training_weights"

VERSION_CARD = {
    "id": "test_version",
    "name": "Test version",
    "kind": "version",
    "fingerprint": "abc123",
    "series": "exam",
    "games_to_play": 20,
    "boards": "library",
    "facts": {},
}


def card(**changes) -> dict:
    return dict(VERSION_CARD, **changes)


@pytest.fixture
def games(tmp_path) -> GameFolder:
    """An empty games folder that has no Google Drive to copy to."""
    return GameFolder(tmp_path / "my_games", drive_pattern=str(tmp_path / "no-drive" / "*"))


@pytest.fixture
def new_game(games):
    """Start a game against a bot. Say who it should pretend to be with `who`."""

    def start(seed=1, human=0, bot="random_legal", rules=EVALUATION_RULES_V2, **conditions):
        draws = random.Random(seed)
        conditions.setdefault("who", dict(VERSION_CARD))
        conditions.setdefault("standard_rules", rules is EVALUATION_RULES_V2)
        conditions.setdefault("folder", games)
        conditions.setdefault("policy", build_policy(bot))
        session = GameSession(
            game_id=f"test{seed:08x}",
            red_setup=random_setup(draws, 0),
            blue_setup=random_setup(draws, 1),
            human_player=human,
            rules=rules,
            policy_seed=seed,
            **conditions,
        )
        session.play_opponent_replies()
        return session

    return start


def play_to_the_end(session, seed=1, stop_after=None) -> None:
    """Make sensible-enough moves for the human until the game is over."""
    draws = random.Random(seed)
    while not session.state.terminal:
        if stop_after is not None and session.state.total_moves >= stop_after:
            return
        options = legal_actions(session.state)
        attacks = [a for a in options if session.state.board[a % 100] is not None]
        action = draws.choice(attacks if attacks and draws.random() < 0.6 else options)
        session.human_move(*decode_action(action))


OLD_RULES = EVALUATION_RULES
