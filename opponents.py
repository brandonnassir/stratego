"""One AI, sitting on one side of one game.

The game keeps the official board. Each AI gets its own copy, which plays the
same moves under the same rules but writes the "could have attacked" notes the
way that AI was trained to read them (see `bomb_fix.py`). The copy is rebuilt
from the list of moves whenever a move was taken back, so it can't drift.

A solo game and a watched game both ask for moves through this class, so there
is one way of consulting an AI.
"""

from __future__ import annotations

import time

from stratego.engine.constants import RulesConfig
from stratego.engine.legal_moves import legal_actions
from stratego.engine.state import GameState
from stratego.evaluation.policy import build_policy_input

from .ai_player import Board
from .bomb_fix import OLD, rules_with_hint


class OpponentError(RuntimeError):
    """The AI couldn't produce a move."""


def describe_rules(rules: RulesConfig) -> dict:
    """The rules in plain values, for a helper program or a saved game."""
    return {
        "rules_version": rules.rules_version,
        "first_player": rules.first_player,
        "battleless_move_limit": rules.battleless_move_limit,
        "absolute_move_limit": rules.absolute_move_limit,
        "context": rules.context,
    }


class OpponentSeat:
    """Asks one AI for its moves, and remembers how that went."""

    def __init__(
        self,
        policy,
        *,
        game_id: str,
        red_setup,
        blue_setup,
        rules: RulesConfig,
        policy_seed: int,
    ) -> None:
        self.policy = policy
        self.policy_seed = policy_seed
        self.game_id = game_id
        self._setups = ([int(p) for p in red_setup], [int(p) for p in blue_setup])
        self._rules = rules
        hint = getattr(policy, "bomb_hint", OLD)
        self._board = Board(red_setup, blue_setup, rules_with_hint(rules, hint), game_id)
        #: Totals for the saved game: how often it looked ahead, and why it didn't.
        self.moves = 0
        self.looked_ahead = 0
        self.problems: "dict[str, int]" = {}
        #: For an AI that varies its moves: when it didn't play its favorite.
        self.varied: "dict[int, dict]" = {}

    def choose(self, state: GameState) -> "tuple[int, list[int], float]":
        """`(move, legal moves, seconds)` for the side to move on the official board."""
        started = time.perf_counter()
        legal = legal_actions(state)
        answer = self._ask(state, legal)
        action = int(answer["action"])
        if action not in legal:
            raise OpponentError(f"the AI chose a move that isn't legal ({action})")
        self.moves += 1
        if answer.get("looked_ahead"):
            self.looked_ahead += 1
        favorite = answer.get("favorite")
        # Moves that were taken back since are no longer part of the game.
        self.varied = {n: row for n, row in self.varied.items() if n <= state.total_moves}
        if favorite is not None and int(favorite) != action:
            self.varied[state.total_moves + 1] = {"played": action, "favorite": int(favorite)}
        if answer.get("problem"):
            reason = str(answer["problem"])
            self.problems[reason] = self.problems.get(reason, 0) + 1
        return action, legal, time.perf_counter() - started

    def _ask(self, state: GameState, legal: "list[int]") -> dict:
        # A version with its own code runs outside the game. It gets the whole
        # game so far and keeps its own board.
        from_moves = getattr(self.policy, "choose_from_moves", None)
        if from_moves is not None:
            return from_moves(
                {
                    "game_id": self.game_id,
                    "red_setup": self._setups[0],
                    "blue_setup": self._setups[1],
                    "rules": describe_rules(self._rules),
                    "actions": [int(action) for action in state.action_history],
                }
            )

        board = self._board.after(state.action_history)
        on_state = getattr(self.policy, "choose_on_state", None)
        if on_state is not None:
            return on_state(board)
        decide_on_state = getattr(self.policy, "decide_on_state", None)
        if decide_on_state is not None:
            return {"action": decide_on_state(board)}

        request = build_policy_input(
            board,
            policy=self.policy.ref,
            policy_seed=self.policy_seed,
            requirements=self.policy.requirements,
            suite_version="stratego_webapp_v1",
            match_id=self.game_id,
            legal=legal,
        )
        return {"action": self.policy.decide_checked(request).selected_action_id}

    def report(self) -> dict:
        """What the saved game says about how the AI's thinking went."""
        said = {
            "moves": self.moves,
            "looked_ahead": self.looked_ahead,
            "problems": dict(self.problems),
        }
        if getattr(self.policy, "varied_moves", 0):
            said["varied"] = [dict(row, move=n) for n, row in sorted(self.varied.items())]
        return said
