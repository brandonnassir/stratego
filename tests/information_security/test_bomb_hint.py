"""The bomb hint is gone from games with fair notes, and old AIs still get the old ones.

Until Phase 19 the engine noted "could have attacked, but didn't" for every piece
except bombs and flags, so a hidden piece without the note gave itself away. The
permutation tests next door can't see that: they swap pieces in a finished position,
after the notes are written. These replay the whole game with the swap in place from
the start. The full proof, over 3,000 saved games, is `scripts/phase19_bomb_fix_proof.py`.
"""

import random
from dataclasses import replace

import numpy as np
import pytest

from stratego.engine.constants import (
    BLUE,
    BOMB,
    EVALUATION_RULES,
    EVALUATION_RULES_V2,
    FLAG,
    OBSERVATION_VERSION,
    OBSERVATION_VERSION_FAIR_NOTES,
    RED,
    SERGEANT,
    RulesConfig,
)
from stratego.engine.events import filter_events_for_observer
from stratego.engine.legal_moves import legal_actions
from stratego.engine.observation import build_observation
from stratego.engine.replay import build_replay_record, rebuild_final_state, rules_from_record
from stratego.engine.setup import random_setup
from stratego.engine.snapshot import clone_state, with_old_notes
from stratego.engine.state import create_game
from stratego.engine.transition import apply_action

FAIR = EVALUATION_RULES_V2
OLD = replace(EVALUATION_RULES_V2, old_notes=True)
#: The inputs that hold the note about an opponent's piece that didn't attack.
NOTE_INPUTS = {96, 97, 98, 99}


def random_game(seed, moves=150):
    draws = random.Random(seed)
    red, blue = random_setup(draws, RED), random_setup(draws, BLUE)
    state = create_game(red, blue, rules=FAIR)
    while not state.terminal and state.total_moves < moves:
        apply_action(state, draws.choice(legal_actions(state)))
    return red, blue, state


def replay(red, blue, actions, rules):
    """The position after each move, as the same object each time."""
    state = create_game(red, blue, rules=rules)
    yield state
    for action in actions:
        apply_action(state, action)
        yield state


def inputs_that_give_it_away(kind, rules, games=40):
    """Trade one of blue's hidden `kind` for a hidden sergeant. Where does red see a difference?"""
    inputs, log_differs, compared = set(), False, 0
    for seed in range(games):
        red, blue, final = random_game(seed)
        still = [p for p in final.pieces_of(BLUE) if p.alive and not p.has_moved and not p.known_to_red]
        ours = [p for p in still if p.true_type == kind]
        sergeants = [p for p in still if p.true_type == SERGEANT]
        if not ours or not sergeants:
            continue
        for piece in ours:
            other = list(blue)
            a, b = piece.piece_id - 40, sergeants[0].piece_id - 40
            other[a], other[b] = other[b], other[a]
            actions = final.action_history
            for one, two in zip(replay(red, blue, actions, rules), replay(red, tuple(other), actions, rules)):
                if one.terminal or two.terminal:
                    break
                gap = np.abs(build_observation(one, RED) - build_observation(two, RED))
                inputs.update(np.nonzero(gap.reshape(127, -1).max(axis=1))[0].tolist())
                if one.acting_player == RED:
                    assert legal_actions(one) == legal_actions(two)
            log_differs |= filter_events_for_observer(one.events, RED) != filter_events_for_observer(two.events, RED)
            compared += 1
    assert compared > 15
    return inputs, log_differs


@pytest.mark.parametrize("kind", [BOMB, FLAG])
def test_with_fair_notes_a_hidden_bomb_or_flag_looks_like_any_other_piece(kind):
    assert inputs_that_give_it_away(kind, FAIR) == (set(), False)


def test_the_same_check_finds_the_hint_in_the_old_notes():
    inputs, log_differs = inputs_that_give_it_away(BOMB, OLD)
    assert inputs and inputs <= NOTE_INPUTS and log_differs


def test_the_moves_and_results_are_the_same_with_either_notes():
    for seed in range(20):
        red, blue, final = random_game(seed, moves=500)
        for fair, old in zip(replay(red, blue, final.action_history, FAIR), replay(red, blue, final.action_history, OLD)):
            assert legal_actions(fair) == legal_actions(old)
            assert (fair.board, fair.terminal_reason, fair.winner) == (old.board, old.terminal_reason, old.winner)


def test_an_old_ai_sees_a_fair_game_exactly_as_it_would_an_old_one():
    changed = 0
    for seed in range(20):
        red, blue, final = random_game(seed)
        for fair, old in zip(replay(red, blue, final.action_history, FAIR), replay(red, blue, final.action_history, OLD)):
            shown = with_old_notes(fair)
            for watcher in (RED, BLUE):
                expected = build_observation(old, watcher)
                assert np.array_equal(build_observation(shown, watcher), expected)
                changed += not np.array_equal(build_observation(fair, watcher), expected)
    assert changed > 100  # there was something to translate


def test_an_old_ai_looking_ahead_keeps_the_old_notes():
    red, blue, final = random_game(3)
    actions = final.action_history
    *_, half = replay(red, blue, actions[:60], FAIR)
    shown = clone_state(with_old_notes(half))
    for action in actions[60:]:
        apply_action(shown, action)
    *_, old = replay(red, blue, actions, OLD)
    assert np.array_equal(build_observation(shown, RED), build_observation(old, RED))
    assert half.rules == FAIR, "the game itself has to stay as it was"


def test_a_game_with_old_notes_is_not_copied():
    state = create_game(*random_game(0)[:2], rules=EVALUATION_RULES)
    assert with_old_notes(state) is state


def test_which_notes_each_set_of_rules_has():
    assert EVALUATION_RULES.observation_version == OBSERVATION_VERSION
    assert OLD.observation_version == OBSERVATION_VERSION
    assert FAIR.observation_version == OBSERVATION_VERSION_FAIR_NOTES
    with pytest.raises(ValueError, match="always has the old notes"):
        RulesConfig(old_notes=True)


@pytest.mark.parametrize("rules", [EVALUATION_RULES, OLD, FAIR])
def test_a_saved_game_remembers_its_notes(rules):
    red, blue, final = random_game(5)
    *_, state = replay(red, blue, final.action_history, rules)
    record = build_replay_record(state, red, blue)
    assert rules_from_record(record) == rules
    again = rebuild_final_state(record)
    assert np.array_equal(build_observation(again, RED), build_observation(state, RED))


def test_a_saved_game_with_impossible_notes_is_refused():
    red, blue, final = random_game(5)
    *_, state = replay(red, blue, final.action_history, EVALUATION_RULES)
    record = replace(build_replay_record(state, red, blue), observation_version=OBSERVATION_VERSION_FAIR_NOTES)
    with pytest.raises(ValueError, match="can't have"):
        rules_from_record(record)
