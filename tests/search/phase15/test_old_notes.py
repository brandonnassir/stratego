"""The AI Brandon plays now picks the same moves in a game with fair notes as in one with the old.

It was trained on the old notes and leans on them, so it has to keep getting them.
"""

import random
from dataclasses import replace

import pytest

from stratego.engine.constants import BLUE, EVALUATION_RULES_V2, IMMOVABLE_TYPES, RED
from stratego.engine.legal_moves import legal_actions
from stratego.engine.setup import random_setup
from stratego.engine.state import create_game
from stratego.engine.transition import apply_action
from stratego.search.phase15.player import MODE_P24_DIRECT, MODE_SELECTED, Phase15SearchPlayer
from stratego.search.phase15.systems import build_engine


def positions(seed, every, moves=160):
    """One random game, twice: with fair notes and with the old."""
    draws = random.Random(seed)
    setups = random_setup(draws, RED), random_setup(draws, BLUE)
    fair = create_game(*setups, rules=EVALUATION_RULES_V2)
    old = create_game(*setups, rules=replace(EVALUATION_RULES_V2, old_notes=True))
    while not fair.terminal and fair.total_moves < moves:
        bombs_noted = any(
            kind == "declined_attack" and fair.pieces[piece].true_type in IMMOVABLE_TYPES
            for piece, kind in fair.behavior_memory
        )
        if bombs_noted and fair.total_moves % every == 0:
            yield fair, old
        action = draws.choice(legal_actions(fair))
        apply_action(fair, action)
        apply_action(old, action)


@pytest.mark.parametrize("mode, every", [(MODE_P24_DIRECT, 5), (MODE_SELECTED, 40)])
def test_the_current_version_plays_the_same_move_with_either_notes(models, mode, every):
    player = Phase15SearchPlayer(
        {MODE_SELECTED: build_engine("p24_b18", models, "TINY")}, models, mode=mode, time_caps={MODE_SELECTED: 60.0}
    )
    compared = 0
    for seed in range(4):
        for fair, old in positions(seed, every):
            assert player.decide(fair, seed=7).action_id == player.decide(old, seed=7).action_id
            compared += 1
    assert compared >= 5
