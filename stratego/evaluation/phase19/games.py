"""Play one game between two seats and log what the repetition rules did.

A seat is the Phase 8 model, playing greedily (always its highest-scoring legal
move, so every game is reproducible), or a handcrafted bot from the evaluation
catalogue.

What is logged for each side
----------------------------
Under the new rules (`stratego_project_v2`):

- `vetoed_two_square`, `vetoed_chasing`: decisions where the model's favourite
  move among everything its pieces could physically do was illegal under that
  rule, so it played its best legal move instead. Neural seats only: a bot's
  preference cannot be observed.
- `restricted_two_square`, `restricted_chasing`: decisions where the rule
  removed at least one move from the side's options.

Under the old rules (`stratego_project_v1`):

- `would_break_two_square`, `would_break_chasing`: decisions where the move
  actually played would have been illegal under the new rules. The old-rules
  engine does not track chases, so this runner keeps that bookkeeping on the
  state itself; the old-rules engine never reads it.
"""

import time
from dataclasses import asdict, dataclass

import torch

from ...engine.constants import (
    BEHAVIOR_EVADE,
    BEHAVIOR_THREAT,
    BLUE,
    OBSERVATION_VERSION,
    RED,
    TERMINAL_OPPONENT_NO_LEGAL_MOVE,
)
from ...engine.events import EVENT_BEHAVIOR
from ...engine.legal_moves import legal_actions, physically_possible_actions
from ...engine.observation import build_observation
from ...engine.repetition_rules import (
    chasing_forbidden,
    two_square_forbidden,
    update_chase_state,
)
from ...engine.replay import terminal_result_label
from ...engine.snapshot import with_old_notes
from ...engine.state import create_game
from ...engine.transition import apply_action
from ...model.action_frame import absolute_legal_actions_to_model, model_action_to_absolute
from ...model.checkpoint import load_checkpoint
from ...model.policy_adapter import greedy_action
from ...model.tokenization import observation_batch_from_numpy, observation_to_tokens
from ..policy import build_policy_input
from ..registry import build_policy, policy_ref


@dataclass
class SideStats:
    decisions: int = 0
    vetoed_two_square: int = 0
    vetoed_chasing: int = 0
    restricted_two_square: int = 0
    restricted_chasing: int = 0
    would_break_two_square: int = 0
    would_break_chasing: int = 0


class NeuralSeat:
    """A model checkpoint playing its highest-scoring legal move, on the CPU.

    It reads the kind of notes it was trained on. In a game with fair notes, an
    older model is shown the old ones, so old and new models can share a game.
    """

    kind = "neural"

    def __init__(self, label: str, checkpoint_path) -> None:
        self.label = label
        model, metadata = load_checkpoint(checkpoint_path, device="cpu", dtype=torch.float32)
        model.eval()
        self.model = model
        self.metadata = metadata
        self.reads = metadata["observation_version"]

    def logits(self, state) -> torch.Tensor:
        if self.reads == OBSERVATION_VERSION:
            state = with_old_notes(state)
        elif self.reads != state.rules.observation_version:
            raise ValueError(f"{self.label} was trained on fair notes, and this game has the old ones")
        observation = build_observation(state, state.acting_player)
        batch = observation_batch_from_numpy(observation, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            return self.model(observation_to_tokens(batch)).policy_logits[0]

    @staticmethod
    def best(logits: torch.Tensor, actions, player: int) -> int:
        """Highest-scoring action among `actions` (engine frame)."""
        model_actions = absolute_legal_actions_to_model(actions, player)
        return model_action_to_absolute(greedy_action(logits, model_actions), player)


class BotSeat:
    """A handcrafted bot from the evaluation catalogue, seeded per game."""

    kind = "bot"

    def __init__(self, policy_id: str, policy_seed: int, policy=None) -> None:
        self.label = policy_id
        self.policy = policy if policy is not None else build_policy(policy_id)
        self.ref = policy_ref(policy_id)
        self.policy_seed = policy_seed

    def choose(self, state, legal) -> int:
        request = build_policy_input(
            state,
            policy=self.ref,
            policy_seed=self.policy_seed,
            requirements=self.policy.requirements,
            legal=legal,
        )
        return int(self.policy.decide(request).selected_action_id)


def _behaviour(events, kind: str) -> bool:
    return any(
        event.get("event_type") == EVENT_BEHAVIOR and event.get("behavior_type") == kind
        for event in events
    )


def play_game(red_seat, blue_seat, red_setup, blue_setup, rules, game_id: str) -> dict:
    """Play one game to the end and return its record."""
    state = create_game(red_setup, blue_setup, rules=rules, game_id=game_id)
    new_rules = rules.two_square_rule_enabled
    seats = {RED: red_seat, BLUE: blue_seat}
    stats = {RED: SideStats(), BLUE: SideStats()}
    started = time.perf_counter()

    while not state.terminal:
        player = state.acting_player
        seat = seats[player]
        side = stats[player]
        legal = legal_actions(state)
        two_square = chasing = set()
        if new_rules:
            physical = physically_possible_actions(state, player)
            two_square = two_square_forbidden(state, player, physical)
            chasing = chasing_forbidden(state, player, physical)
            side.restricted_two_square += bool(two_square)
            side.restricted_chasing += bool(chasing)

        if seat.kind == "neural":
            logits = seat.logits(state)
            chosen = seat.best(logits, legal, player)
            if two_square or chasing:
                preferred = seat.best(logits, physical, player)
                side.vetoed_two_square += preferred in two_square
                side.vetoed_chasing += preferred in chasing
        else:
            chosen = seat.choose(state, legal)

        if not new_rules:
            side.would_break_two_square += bool(two_square_forbidden(state, player, [chosen]))
            side.would_break_chasing += bool(chasing_forbidden(state, player, [chosen]))
        side.decisions += 1

        source = chosen // 100
        mover_id = state.board[source]
        events = apply_action(state, chosen, legal=legal)
        if not new_rules:
            update_chase_state(
                state,
                player,
                mover_id,
                source,
                is_threat=_behaviour(events, BEHAVIOR_THREAT),
                is_evade=_behaviour(events, BEHAVIOR_EVADE),
            )

    # A side that loses for want of a legal move while its pieces could still
    # physically move was stranded by the new rules.
    stranded_by_rules = None
    if state.terminal_reason == TERMINAL_OPPONENT_NO_LEGAL_MOVE:
        loser = BLUE if state.winner == RED else RED
        if physically_possible_actions(state, loser):
            stranded_by_rules = "red" if loser == RED else "blue"

    return {
        "game_id": game_id,
        "rules_version": rules.rules_version,
        "red": red_seat.label,
        "blue": blue_seat.label,
        "result": terminal_result_label(state),
        "terminal_reason": state.terminal_reason,
        "plies": state.total_moves,
        "stranded_by_rules": stranded_by_rules,
        "sides": {"red": asdict(stats[RED]), "blue": asdict(stats[BLUE])},
        "actions": list(state.action_history),
        "seconds": round(time.perf_counter() - started, 3),
    }
