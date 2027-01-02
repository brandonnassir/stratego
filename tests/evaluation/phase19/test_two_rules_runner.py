"""The Phase 19 baseline boards and the game runner behind the `two_rules` run."""

from dataclasses import replace

import pytest

from stratego.engine.constants import (
    BLUE,
    EVALUATION_RULES,
    EVALUATION_RULES_V2,
    RED,
)
from stratego.engine.replay import ReplayRecord, rebuild_final_state
from stratego.engine.setup import serialize_setup
from stratego.evaluation.phase19.boards import BOARD_COUNT, baseline_boards, boards_digest
from stratego.evaluation.phase19.games import BotSeat, NeuralSeat, play_game

PHASE8_EXPORT = "checkpoints/phase8/agent07/warmstart_eval.pt"

#: The board set used by every Phase 19 comparison. A different value means a
#: different board set, which must get a new name.
BASELINE_BOARDS_DIGEST = "34661f971c378442"


@pytest.fixture(scope="module")
def boards():
    return baseline_boards()


def test_the_baseline_board_set_is_fixed(boards):
    assert len(boards) == BOARD_COUNT
    assert boards_digest(boards).startswith(BASELINE_BOARDS_DIGEST)


def test_each_setup_is_red_once_and_blue_once_and_never_faces_itself(boards):
    reds = [board.red_setup_id for board in boards]
    blues = [board.blue_setup_id for board in boards]
    assert len(set(reds)) == BOARD_COUNT
    assert set(reds) == set(blues)
    assert all(board.red_setup_id != board.blue_setup_id for board in boards)


def test_the_setups_come_from_the_held_out_splits(boards):
    from stratego.setups.library import read_library_jsonl

    split = {entry.base_setup_id: entry.split for entry in read_library_jsonl("data/setups/setup_library_v1.jsonl")}
    counts = {"test": 0, "validation": 0}
    for board in boards:
        counts[split[board.red_setup_id]] += 1
    assert counts == {"test": 800, "validation": 200}


def test_boards_reach_the_engine_correctly_oriented(boards):
    from stratego.engine.state import create_game

    for board in boards[:50]:
        red, blue = board.engine_setups()
        create_game(red, blue)  # validates both armies for their colour


def _replays(game, red, blue, rules):
    record = ReplayRecord(
        replay_version="replay_v1",
        rules_version=rules.rules_version,
        observation_version="observation_v2_1_127ch",
        event_schema_version="event_schema_v1",
        game_id=game["game_id"],
        red_setup=serialize_setup(red),
        blue_setup=serialize_setup(blue),
        first_player="red",
        battleless_move_limit=rules.battleless_move_limit,
        absolute_move_limit=rules.absolute_move_limit,
        rules_context=rules.context,
        actions=game["actions"],
        terminal_result=game["result"],
        terminal_reason=game["terminal_reason"],
        total_moves=game["plies"],
    )
    final = rebuild_final_state(record)
    return final.terminal_reason == game["terminal_reason"] and final.total_moves == game["plies"]


@pytest.mark.parametrize("rules", [EVALUATION_RULES, EVALUATION_RULES_V2])
def test_a_bot_game_finishes_and_replays(boards, rules):
    red, blue = boards[3].engine_setups()
    game = play_game(
        BotSeat("basic_heuristic", 11), BotSeat("stress_draw_seeker", 12), red, blue, rules, "test-bots"
    )
    assert game["result"] in ("red_win", "blue_win", "draw")
    assert game["sides"]["red"]["decisions"] + game["sides"]["blue"]["decisions"] == game["plies"]
    assert _replays(game, red, blue, rules)


def test_the_phase8_model_plays_both_rule_sets_and_replays(boards):
    phase8 = NeuralSeat("phase8", PHASE8_EXPORT)
    red, blue = boards[0].engine_setups()
    for rules in (EVALUATION_RULES, EVALUATION_RULES_V2):
        game = play_game(phase8, BotSeat("strategic_rule_based", 5), red, blue, rules, "test-phase8")
        assert _replays(game, red, blue, rules)
        if rules is EVALUATION_RULES:
            # Old rules: nothing is ever vetoed or restricted.
            side = game["sides"]["red"]
            assert side["vetoed_two_square"] == side["vetoed_chasing"] == 0
            assert side["restricted_two_square"] == side["restricted_chasing"] == 0
        else:
            # New rules: the would-break counters are only kept for old-rules games.
            side = game["sides"]["red"]
            assert side["would_break_two_square"] == side["would_break_chasing"] == 0


def test_phase8_reads_its_old_notes_in_a_game_with_fair_ones(boards):
    """Phase 8 and a new AI can share a game: the moves come out as if the notes were the old ones."""
    phase8 = NeuralSeat("phase8", PHASE8_EXPORT)
    red, blue = boards[1].engine_setups()
    games = [
        play_game(phase8, BotSeat("strategic_rule_based", 5), red, blue, rules, "test-notes")
        for rules in (EVALUATION_RULES_V2, replace(EVALUATION_RULES_V2, old_notes=True))
    ]
    assert games[0]["actions"] == games[1]["actions"]


def test_an_ai_trained_on_fair_notes_is_not_shown_old_ones(boards):
    from stratego.engine.state import create_game

    newer = NeuralSeat("newer", PHASE8_EXPORT)
    newer.reads = "observation_v2_2_127ch"
    with pytest.raises(ValueError, match="trained on fair notes"):
        newer.logits(create_game(*boards[1].engine_setups(), rules=EVALUATION_RULES))
