"""Taking turns, taking back moves, and what happens when the AI fails."""

import pytest
from stratego.engine.actions import decode_action, encode_action
from stratego.engine.constants import EVALUATION_RULES_V2, MARSHAL, SETUP_SQUARES
from stratego.engine.legal_moves import legal_actions
from stratego.evaluation.registry import build_policy

from webapp2.bomb_fix import FIXED, OLD, hint_of
from webapp2.session import SessionError
from webapp2.views import blocked_move_map, game_payload

from .conftest import OLD_RULES, play_to_the_end


class Flaky:
    """An AI that breaks on demand."""

    policy_id = "flaky"
    policy_version = "1"
    description = ""
    broken = False

    def choose_on_state(self, state):
        if self.broken:
            raise RuntimeError("the model fell over")
        return {"action": legal_actions(state)[0], "looked_ahead": True}


def test_when_the_ai_fails_your_move_is_put_back(new_game):
    ai = Flaky()
    session = new_game(seed=1, policy=ai)
    before = list(session.state.action_history)
    move = decode_action(legal_actions(session.state)[0])
    ai.broken = True
    with pytest.raises(SessionError, match="put back"):
        session.human_move(*move)
    assert session.state.action_history == before and not session.can_undo()
    assert session.your_seconds == [] and session.takebacks == 0
    ai.broken = False
    session.human_move(*move)
    assert session.state.total_moves == 2


def test_an_ai_that_picks_an_illegal_move_is_stopped(new_game):
    ai = Flaky()
    session = new_game(seed=1, policy=ai)
    ai.choose_on_state = lambda state: {"action": encode_action(0, 1)}
    with pytest.raises(SessionError, match="isn't legal"):
        session.human_move(*decode_action(legal_actions(session.state)[0]))


def test_the_ai_reads_the_notes_it_was_trained_with(new_game):
    seen = []

    class Reader(Flaky):
        def choose_on_state(self, state):
            seen.append(hint_of(state))
            return super().choose_on_state(state)

    for hint in (OLD, FIXED):
        ai = Reader()
        ai.bomb_hint = hint
        session = new_game(seed=1, policy=ai)
        session.human_move(*decode_action(legal_actions(session.state)[0]))
        assert seen.pop() == hint and hint_of(session.state) == FIXED


def test_the_ais_board_follows_takebacks(new_game):
    session = new_game(seed=3, policy=build_policy("tactical_rule_based"))
    play_to_the_end(session, seed=3, stop_after=30)
    session.undo()
    session.undo()
    play_to_the_end(session, seed=4, stop_after=60)
    board = session.opponent._board.after(session.state.action_history)
    assert board.board == session.state.board and board.total_moves == session.state.total_moves
    assert len(session.your_seconds) + len(session.ai_seconds) == session.state.total_moves


def shuffle(session, times):
    """Move one red piece forward and back until it has crossed the line `times` times."""
    state = session.state
    for action in legal_actions(state):
        source, destination = decode_action(action)
        if abs(source - destination) == 10 and state.board[destination] is None:
            break
    for _ in range(times):
        session.human_move(source, destination)
        source, destination = destination, source
    return source, destination


def test_the_page_can_say_why_a_square_is_blocked(new_game):
    session = new_game(seed=2, bot="stress_draw_seeker")
    source, destination = shuffle(session, 3)
    assert blocked_move_map(session.state, 0)[str(source)][str(destination)] == "shuffling"
    assert destination not in game_payload(session)["legal"].get(str(source), [])

    old = new_game(seed=2, bot="stress_draw_seeker", rules=OLD_RULES)
    source, destination = shuffle(old, 3)
    assert blocked_move_map(old.state, 0) == {}
    assert destination in game_payload(old)["legal"][str(source)]


def test_nothing_hidden_reaches_the_browser(new_game):
    session = new_game(seed=7, bot="tactical_rule_based", rules=EVALUATION_RULES_V2)
    play_to_the_end(session, seed=7, stop_after=40)
    payload = game_payload(session)
    marshal = session.setups[1].index(MARSHAL)
    square = SETUP_SQUARES[1][marshal]
    piece = session.state.piece_at(square)
    if piece is not None and piece.owner == 1 and not piece.known_to(0):
        shown = payload["board"]["squares"][square]["piece"]
        assert shown["hidden"] and shown["piece_type"] is None
    assert payload["reveal"] is None and "engine_order" not in str(payload)
