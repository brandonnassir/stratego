"""The two repetition rules of `stratego_project_v2` (Phase 19).

Rule text (arXiv 2511.07312, Appendix A), as implemented in
`stratego/engine/repetition_rules.py`:

- two-square rule: a piece may not cross the same boundary between two squares
  on more than three consecutive turns of its owner;
- continuous-chasing rule: a chasing player may not make a threat that produces
  a position already seen during the chase, unless the threat returns the moved
  piece to the square it left on the chaser's previous turn.

`stratego_project_v1` keeps neither rule; `test_rule_exclusions.py` still
covers that.
"""

import hashlib
import json
import random

import pytest

from stratego.engine.actions import encode_action
from stratego.engine.constants import (
    BLUE,
    EVALUATION_RULES_V2,
    RED,
    RULES_VERSION,
    RULES_VERSION_V2,
    TERMINAL_OPPONENT_NO_LEGAL_MOVE,
    TRAINING_RULES,
    TRAINING_RULES_V2,
    RulesConfig,
    repetition_rules_enabled_for,
)
from stratego.engine.invariants import check_invariants
from stratego.engine.legal_moves import (
    generate_actions_for_player,
    has_legal_action,
    legal_actions,
    physically_possible_actions,
)
from stratego.engine.permutation import permute_hidden_identities
from stratego.engine.random_play import make_random_setups, play_random_game
from stratego.engine.replay import ReplayRecord, build_replay_record, rebuild_final_state
from stratego.engine.repetition_rules import boundaries_crossed, repetition_vetoes
from stratego.engine.snapshot import clone_state, create_snapshot, restore_snapshot
from stratego.engine.state import create_game, state_fingerprint
from stratego.engine.transition import apply_action
from tests.helpers import make_position, play, square

#: v2 with draw limits far away, so targeted tests never end on the counters.
V2 = RulesConfig(
    rules_version=RULES_VERSION_V2,
    battleless_move_limit=10_000,
    absolute_move_limit=10_000,
    two_square_rule_enabled=True,
    continuous_chasing_rule_enabled=True,
)
V1 = RulesConfig(battleless_move_limit=10_000, absolute_move_limit=10_000)


def action(move: str) -> int:
    source, destination = move.split()
    return encode_action(square(source), square(destination))


def is_legal(state, move: str) -> bool:
    return action(move) in legal_actions(state)


def vetoes(state):
    """`(two-square vetoes, chasing vetoes)` for the acting player, as move text."""
    from stratego.engine.coordinates import square_name

    def names(actions):
        return {f"{square_name(a // 100)} {square_name(a % 100)}" for a in actions}

    physical = physically_possible_actions(state, state.acting_player)
    two_square, chasing = repetition_vetoes(state, state.acting_player, physical)
    return names(two_square), names(chasing)


# ---------------------------------------------------------------------------
# Rules identity
# ---------------------------------------------------------------------------


def test_v2_presets_enable_both_rules_with_the_v1_limits():
    for rules, limit in ((TRAINING_RULES_V2, 100), (EVALUATION_RULES_V2, 200)):
        assert rules.rules_version == RULES_VERSION_V2
        assert rules.two_square_rule_enabled and rules.continuous_chasing_rule_enabled
        assert rules.battleless_move_limit == limit
        assert rules.absolute_move_limit == 4000


def test_v1_still_refuses_the_rules():
    with pytest.raises(ValueError, match="deliberately"):
        RulesConfig(two_square_rule_enabled=True)
    with pytest.raises(ValueError, match="deliberately"):
        RulesConfig(continuous_chasing_rule_enabled=True)


def test_v2_always_plays_with_both_rules():
    with pytest.raises(ValueError, match="both"):
        RulesConfig(rules_version=RULES_VERSION_V2)
    with pytest.raises(ValueError, match="both"):
        RulesConfig(rules_version=RULES_VERSION_V2, two_square_rule_enabled=True)


def test_a_rules_identity_says_whether_the_rules_are_on():
    assert repetition_rules_enabled_for(RULES_VERSION) is False
    assert repetition_rules_enabled_for(RULES_VERSION_V2) is True
    with pytest.raises(ValueError):
        repetition_rules_enabled_for("stratego_project_v9")


# ---------------------------------------------------------------------------
# Two-square rule
# ---------------------------------------------------------------------------


def test_boundaries_crossed_by_one_step_and_by_a_scout_run():
    assert boundaries_crossed(square("a1"), square("a2")) == {(square("a1"), square("a2"))}
    assert boundaries_crossed(square("a2"), square("a1")) == {(square("a1"), square("a2"))}
    assert boundaries_crossed(square("a1"), square("a4")) == {
        (square("a1"), square("a2")),
        (square("a2"), square("a3")),
        (square("a3"), square("a4")),
    }
    with pytest.raises(ValueError):
        boundaries_crossed(square("a1"), square("b2"))


def back_and_forth_position(rules=V2):
    # Blue alternates two captains, so blue is never restricted itself.
    return make_position(
        red={"a1": "captain", "e1": "captain", "j1": "flag"},
        blue={"a10": "captain", "c10": "captain", "j10": "flag"},
        acting_player=RED,
        rules=rules,
    )


def test_the_fourth_crossing_of_the_same_boundary_is_illegal():
    state = back_and_forth_position()
    play(state, "a1 a2", "a10 a9", "a2 a1", "c10 c9", "a1 a2", "a9 a10")
    assert not is_legal(state, "a2 a1")
    assert vetoes(state) == ({"a2 a1"}, set())
    # The same piece may still move anywhere else, and other pieces are free.
    assert is_legal(state, "a2 a3")
    assert is_legal(state, "a2 b2")
    assert is_legal(state, "e1 e2")


def test_under_v1_the_fourth_crossing_stays_legal():
    state = back_and_forth_position(rules=V1)
    play(state, "a1 a2", "a10 a9", "a2 a1", "c10 c9", "a1 a2", "a9 a10")
    assert is_legal(state, "a2 a1")


def test_moving_another_piece_restarts_the_count():
    state = back_and_forth_position()
    play(state, "a1 a2", "a10 a9", "a2 a1", "c10 c9", "e1 e2", "a9 a10")
    # The run was broken, so the captain gets three fresh crossings.
    for red_move, blue_move in (("a1 a2", "c9 c10"), ("a2 a1", "a10 a9"), ("a1 a2", "c10 c9")):
        assert is_legal(state, red_move)
        play(state, red_move, blue_move)
    assert not is_legal(state, "a2 a1")


def test_an_attack_is_never_blocked_and_breaks_the_run():
    state = make_position(
        red={"a2": "captain", "j1": "flag"},
        blue={"b5": "scout", "j9": "captain", "i9": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V2,
    )
    # Red crosses a2|a3 three times; meanwhile the blue scout slips into a2.
    play(state, "a2 a3", "b5 b2", "a3 a2", "j9 j8", "a2 a3", "b2 a2")
    # The fourth crossing is an attack on the scout: always allowed.
    assert is_legal(state, "a3 a2")
    play(state, "a3 a2")
    assert state.piece_at(square("a2")).owner == RED
    # The attack broke the run: three fresh crossings, then the fourth is illegal.
    for blue_move, red_move in (("i9 i8", "a2 a3"), ("j8 j9", "a3 a2"), ("i8 i9", "a2 a3")):
        play(state, blue_move)
        assert is_legal(state, red_move)
        play(state, red_move)
    play(state, "j9 j8")
    assert not is_legal(state, "a3 a2")


def test_a_scout_run_counts_every_boundary_it_crosses():
    state = make_position(
        red={"a1": "scout", "j1": "flag"},
        blue={"j9": "captain", "i9": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V2,
    )
    play(state, "a1 a4", "j9 j8", "a4 a2", "i9 i8", "a2 a4", "j8 j9")
    # Crossed on all three turns: a2|a3 and a3|a4.
    assert not is_legal(state, "a4 a3")
    assert not is_legal(state, "a4 a2")
    assert not is_legal(state, "a4 a1")
    # Upward crosses only a4|a5 onwards, which was never crossed.
    assert is_legal(state, "a4 a5")
    assert is_legal(state, "a4 b4")


def test_blue_is_bound_too():
    state = make_position(
        red={"a1": "captain", "c1": "captain", "j1": "flag"},
        blue={"a10": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V2,
    )
    play(state, "a1 a2", "a10 a9", "c1 c2", "a9 a10", "a2 a1", "a10 a9", "c2 c1")
    assert state.acting_player == BLUE
    assert not is_legal(state, "a9 a10")
    assert is_legal(state, "a9 a8")


def test_a_player_stranded_by_the_rule_loses():
    """A captain boxed in by its own bombs can only shuttle a1-a2."""
    pieces = {
        "red": {"a1": "captain", "b1": "bomb", "b2": "bomb", "a3": "bomb", "j1": "flag"},
        "blue": {"a10": "captain", "b10": "captain", "j10": "flag"},
    }
    moves = ("a1 a2", "a10 a9", "a2 a1", "b10 b9", "a1 a2", "a9 a10")

    state = make_position(red=pieces["red"], blue=pieces["blue"], rules=V2)
    play(state, *moves)
    assert state.terminal
    assert state.terminal_reason == TERMINAL_OPPONENT_NO_LEGAL_MOVE
    assert state.winner == BLUE

    v1_state = make_position(red=pieces["red"], blue=pieces["blue"], rules=V1)
    play(v1_state, *moves)
    assert not v1_state.terminal


# ---------------------------------------------------------------------------
# Continuous-chasing rule
# ---------------------------------------------------------------------------

#: The twelve squares around the lake block c5-d6, in order. Consecutive
#: squares are orthogonally adjacent; squares two apart never are.
RING = ["b4", "c4", "d4", "e4", "e5", "e6", "e7", "d7", "c7", "b7", "b6", "b5"]


def lake_chase_position():
    """Red's captain on b4 hunts blue's captain on d4 around the lake."""
    return make_position(
        red={"b4": "captain", "j2": "captain", "j1": "flag"},
        blue={"d4": "captain", "j8": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V2,
    )


def chase_round(index: int) -> tuple[str, str]:
    """Red's threat and blue's evade in round `index` (1-based)."""
    red_move = f"{RING[(index - 1) % 12]} {RING[index % 12]}"
    blue_move = f"{RING[(index + 1) % 12]} {RING[(index + 2) % 12]}"
    return red_move, blue_move


def test_a_full_lap_of_the_lake_makes_the_next_threat_illegal():
    state = lake_chase_position()
    for index in range(1, 13):
        red_move, blue_move = chase_round(index)
        assert is_legal(state, red_move), f"threat {index} should be legal"
        events = play(state, red_move, blue_move)
        kinds = [{event.get("behavior_type") for event in batch} for batch in events]
        assert "threat" in kinds[0] and "evade" in kinds[1], f"round {index} is not a chase"
    # Both captains are back where they started; the 13th threat repeats the
    # position after the 1st.
    assert state.piece_at(square("b4")) is not None and state.piece_at(square("d4")) is not None
    assert not is_legal(state, "b4 c4")
    assert vetoes(state) == (set(), {"b4 c4"})
    # Only that threat is affected.
    assert is_legal(state, "b4 a4")
    assert is_legal(state, "b4 b3")
    assert is_legal(state, "j2 j3")


def test_under_v1_the_lap_can_repeat_forever():
    state = make_position(
        red={"b4": "captain", "j2": "captain", "j1": "flag"},
        blue={"d4": "captain", "j8": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V1,
    )
    for index in range(1, 37):
        play(state, *chase_round(index))
    assert is_legal(state, "b4 c4")


def test_a_chase_ends_when_the_chaser_makes_any_other_move():
    state = lake_chase_position()
    for index in range(1, 6):
        play(state, *chase_round(index))
    assert state.chase_positions[RED] is not None
    # Red steps aside with another piece (not a threat), then steps back, so
    # the board is as it was but the chase is over.
    play(state, "j2 j3")
    assert state.chase_positions[RED] is None
    play(state, "j8 j7", "j3 j2", "j7 j8")
    # A new chase starts at round 6. The first round's position belongs only to
    # the old chase, so the threat that recreates it is legal this time.
    for index in range(6, 13):
        play(state, *chase_round(index))
    assert is_legal(state, "b4 c4")


def test_a_chase_ends_when_the_chased_player_does_not_evade():
    state = lake_chase_position()
    play(state, "b4 c4")
    assert state.chase_positions[RED] is not None
    play(state, "j8 j7")  # blue ignores the threat
    assert state.chase_positions[RED] is None


def test_the_return_move_is_allowed_but_still_limited_by_the_two_square_rule():
    state = make_position(
        red={"a2": "captain", "j1": "flag"},
        blue={"b1": "captain", "j10": "flag"},
        acting_player=RED,
        rules=V2,
    )
    # Red threatens from a1, blue steps to b2; red threatens from a2, blue
    # steps back to b1.
    play(state, "a2 a1", "b1 b2", "a1 a2", "b2 b1")
    # a2-a1 repeats the position after red's first threat, but it returns the
    # captain to the square it left on red's previous turn: allowed.
    assert is_legal(state, "a2 a1")
    assert vetoes(state) == (set(), set())
    play(state, "a2 a1", "b1 b2")
    # The next return would be the captain's fourth crossing of a1|a2.
    assert not is_legal(state, "a1 a2")
    assert vetoes(state) == ({"a1 a2"}, set())


def test_hidden_piece_types_never_change_legality():
    state = lake_chase_position()
    for index in range(1, 13):
        play(state, *chase_round(index))
    expected = legal_actions(state)
    rng = random.Random(7)
    for _ in range(20):
        permuted, info = permute_hidden_identities(state, RED, rng)
        assert legal_actions(permuted) == expected


def test_snapshots_and_replays_keep_the_chase():
    state = lake_chase_position()
    for index in range(1, 13):
        play(state, *chase_round(index))
    restored = restore_snapshot(create_snapshot(state))
    assert legal_actions(restored) == legal_actions(state)
    assert not is_legal(restored, "b4 c4")
    assert state_fingerprint(clone_state(state)) == state_fingerprint(state)


# ---------------------------------------------------------------------------
# Whole games
# ---------------------------------------------------------------------------


def _play_v2_game(seed: int, rules=TRAINING_RULES_V2):
    """A random v2 game that often moves a piece straight back, so both rules bite."""
    rng = random.Random(seed)
    red_setup, blue_setup = make_random_setups(seed)
    state = create_game(red_setup, blue_setup, rules=rules, game_id=f"v2-{seed}")
    while not state.terminal:
        legal = legal_actions(state)
        assert legal, "a live state must offer a legal move"
        assert has_legal_action(state, state.acting_player)
        assert legal == generate_actions_for_player(state, state.acting_player)
        choice = legal[rng.randrange(len(legal))]
        own = [move for move in state.recent_moves if move.player == state.acting_player]
        if own and rng.random() < 0.6:
            back = encode_action(own[-1].destination, own[-1].source)
            if back in legal:
                choice = back
        apply_action(state, choice, legal=legal)
    return state, red_setup, blue_setup


@pytest.mark.parametrize("rules", [TRAINING_RULES_V2, EVALUATION_RULES_V2])
def test_random_v2_games_finish_and_replay_exactly(rules):
    for seed in range(15):
        state, red_setup, blue_setup = _play_v2_game(seed, rules)
        check_invariants(state)
        record = build_replay_record(state, red_setup, blue_setup)
        replayed = rebuild_final_state(ReplayRecord.from_json(record.to_json()))
        assert state_fingerprint(replayed) == state_fingerprint(state)


def test_v1_random_play_is_unchanged_by_phase_19():
    """Action histories of 30 seeded v1 games, pinned before the v2 rules existed."""
    digest = hashlib.sha256()
    for seed in range(30):
        state, record = play_random_game(seed, rules=TRAINING_RULES)
        digest.update(json.dumps([seed, record.actions, state.terminal_reason]).encode())
    assert digest.hexdigest() == V1_RANDOM_PLAY_DIGEST


#: Computed from the engine as it stood at commit 7f4eeaf, before Phase 19.
V1_RANDOM_PLAY_DIGEST = "683bb35a1b67b90a8bb0a62e8d2a0ff0efa50ebe91d5b7ffce1285762a9ce856"
