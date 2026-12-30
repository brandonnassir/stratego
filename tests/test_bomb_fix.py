"""The bomb fix: no hidden piece can be told apart by its notes any more."""

import random

import numpy as np
from stratego.engine.actions import decode_action
from stratego.engine.constants import BOMB, EVALUATION_RULES_V2, IMMOVABLE_TYPES
from stratego.engine.coordinates import are_adjacent
from stratego.engine.legal_moves import legal_actions
from stratego.engine.observation import build_observation
from stratego.engine.setup import random_setup
from stratego.engine.snapshot import clone_state, create_snapshot, restore_snapshot
from stratego.engine.state import create_game
from stratego.engine.transition import apply_action

from webapp2.bomb_fix import FIXED, OLD, hint_of, rules_with_hint

from .conftest import play_to_the_end


def replay(red, blue, actions, hint):
    state = create_game(red, blue, rules=rules_with_hint(EVALUATION_RULES_V2, hint))
    yield state
    for action in actions:
        apply_action(state, action)
        yield state


def random_game(seed, moves=120):
    draws = random.Random(seed)
    red, blue = random_setup(draws, 0), random_setup(draws, 1)
    state = create_game(red, blue, rules=EVALUATION_RULES_V2)
    actions = []
    while not state.terminal and len(actions) < moves:
        actions.append(draws.choice(legal_actions(state)))
        apply_action(state, actions[-1])
    return red, blue, actions, state


def swap_two_hidden_pieces(blue, state):
    """Blue's army with a hidden bomb or flag traded for a piece that could have moved."""
    still = [
        p for p in state.pieces_of(1) if p.alive and not p.has_moved and not p.known_to_red
    ]
    fixed = [p for p in still if p.true_type in IMMOVABLE_TYPES]
    movable = [p for p in still if p.true_type not in IMMOVABLE_TYPES]
    # Prefer a piece that red is standing next to: that is where the bug shows.
    reds = [q.current_square for q in state.live_pieces_of(0)]
    fixed.sort(key=lambda p: not any(are_adjacent(p.current_square, q) for q in reds))
    if not fixed or not movable:
        return None
    a, b = fixed[0].piece_id - 40, movable[0].piece_id - 40
    swapped = list(blue)
    swapped[a], swapped[b] = swapped[b], swapped[a]
    return tuple(swapped)


def differing_inputs(hint, games=60):
    """Input channels where red sees a difference between the two armies."""
    channels, compared = set(), 0
    for seed in range(games):
        red, blue, actions, final = random_game(seed)
        other = swap_two_hidden_pieces(blue, final)
        if other is None:
            continue
        try:
            pairs = list(zip(replay(red, blue, actions, hint), replay(red, other, actions, hint)))
        except Exception:  # the swap made one of the moves impossible
            continue
        for one, two in zip(replay(red, blue, actions, hint), replay(red, other, actions, hint)):
            if one.terminal or two.terminal:
                break
            gap = np.abs(build_observation(one, 0) - build_observation(two, 0))
            channels.update(np.nonzero(gap.reshape(127, -1).max(axis=1))[0].tolist())
        compared += bool(pairs)
    assert compared > 20
    return channels


def test_the_old_notes_give_hidden_bombs_away():
    assert differing_inputs(OLD) and differing_inputs(OLD) <= {96, 97, 98, 99}


def test_the_fixed_notes_dont():
    assert differing_inputs(FIXED) == set()


def test_the_rules_of_play_are_the_same_either_way():
    for seed in range(25):
        red, blue, actions, _final = random_game(seed, moves=400)
        for old, fixed in zip(
            replay(red, blue, actions, OLD), replay(red, blue, actions, FIXED)
        ):
            assert legal_actions(old) == legal_actions(fixed)
            assert (old.terminal, old.winner, old.board) == (fixed.terminal, fixed.winner, fixed.board)


def test_copies_made_by_the_look_ahead_keep_the_choice():
    red, blue, actions, _final = random_game(3)
    for hint in (OLD, FIXED):
        *_, state = replay(red, blue, actions, hint)
        assert hint_of(state) == hint
        assert hint_of(clone_state(state)) == hint
        assert hint_of(restore_snapshot(create_snapshot(state))) == hint


def test_a_bomb_next_to_an_enemy_gets_the_note():
    """The engine on its own never writes one for a bomb. The fix does."""
    noted = 0
    for seed in range(40):
        red, blue, actions, plain = random_game(seed, moves=60)
        *_, fixed = replay(red, blue, actions, FIXED)
        for bomb in (p.piece_id for p in plain.pieces if p.true_type == BOMB):
            assert plain.behavior_event(bomb, "declined_attack") is None
            noted += fixed.behavior_event(bomb, "declined_attack") is not None
    assert noted > 10


def test_the_move_log_in_the_browser_doesnt_leak(new_game):
    """The page can show these notes, so they have to be the fixed ones."""
    from webapp2.views import game_payload

    session = new_game(seed=5, bot="random_legal")
    play_to_the_end(session, seed=5, stop_after=150)
    assert hint_of(session.state) == FIXED
    assert "true_type" not in str(game_payload(session))
