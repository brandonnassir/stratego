"""Legal-action generation and the 10,000-entry legality mask.

Specification sources:

- `01_official_rules.md` sections 3, 4, 5 (movement, Scout, immobility)
- `03_game_engine_spec.md` section 9
- `04_engine_validation_plan.md` sections 4, 5, 6, 13

The no-battle and absolute-move limits are *termination* rules. They never
restrict which moves are legal.

Under `stratego_project_v1` legality is pure movement geometry and nothing here
inspects move history. Under `stratego_project_v2` the two repetition rules of
`repetition_rules.py` additionally remove moves for the player about to move;
they never remove an attack.
"""

import numpy as np

from .actions import encode_action
from .constants import ACTION_SPACE_SIZE, IMMOVABLE_TYPES, SCOUT
from .coordinates import NEIGHBOURS, RAYS
from .repetition_rules import repetition_vetoes
from .state import GameState


def _repetition_rules_on(state: GameState) -> bool:
    rules = state.rules
    return rules.two_square_rule_enabled or rules.continuous_chasing_rule_enabled


def generate_actions_for_player(state: GameState, player: int) -> list[int]:
    """All legal action identifiers for `player`.

    For the acting player this is the legal-move list. For the other player it
    is every move their pieces could physically make, because under
    `stratego_project_v2` their repetition restrictions depend on the move that
    has not been played yet. Under `stratego_project_v1` the two coincide.

    Returned in ascending order, which makes the list deterministic and lets it
    be compared directly against the mask.
    """
    if player == state.acting_player:
        return actions_for_next_turn(state, player)
    return physically_possible_actions(state, player)


def actions_for_next_turn(state: GameState, player: int) -> list[int]:
    """Legal actions for `player`, who is the acting player or about to be.

    The terminal check calls this for the next mover before the turn passes to
    them, which is why it does not read `state.acting_player`.
    """
    actions = physically_possible_actions(state, player)
    if _repetition_rules_on(state) and actions:
        two_square, chasing = repetition_vetoes(state, player, actions)
        if two_square or chasing:
            blocked = two_square | chasing
            actions = [action for action in actions if action not in blocked]
    return actions


def physically_possible_actions(state: GameState, player: int) -> list[int]:
    """Every move `player`'s pieces can make by movement geometry alone.

    This is the complete legal-move list under `stratego_project_v1`.
    """
    board = state.board
    pieces = state.pieces
    actions: list[int] = []

    for record in state.pieces_of(player):
        if not record.alive:
            continue
        if record.true_type in IMMOVABLE_TYPES:
            # Flag and Bomb never generate an action in any position.
            continue

        source = record.current_square

        if record.true_type == SCOUT:
            # Cardinal ray movement: any positive number of unobstructed
            # squares. The precomputed rays already stop at board edges and at
            # lakes, so only occupancy has to be handled here.
            for ray in RAYS[source]:
                for destination in ray:
                    occupant = board[destination]
                    if occupant is None:
                        actions.append(encode_action(source, destination))
                        continue
                    # The first occupied square terminates the ray. It is a
                    # legal attack only if the occupant belongs to the opponent.
                    if pieces[occupant].owner != player:
                        actions.append(encode_action(source, destination))
                    break
        else:
            for destination in NEIGHBOURS[source]:
                occupant = board[destination]
                if occupant is None or pieces[occupant].owner != player:
                    actions.append(encode_action(source, destination))

    actions.sort()
    return actions


def has_legal_action(state: GameState, player: int) -> bool:
    """Whether `player` has at least one legal action, with early exit.

    Agrees with :func:`generate_actions_for_player` for either player under
    both rules identities.
    """
    if _repetition_rules_on(state) and player == state.acting_player:
        return bool(actions_for_next_turn(state, player))
    return has_physical_action(state, player)


def has_physical_action(state: GameState, player: int) -> bool:
    """Whether any of `player`'s pieces can physically move, with early exit."""
    board = state.board
    pieces = state.pieces

    for record in state.pieces_of(player):
        if not record.alive or record.true_type in IMMOVABLE_TYPES:
            continue
        source = record.current_square
        if record.true_type == SCOUT:
            for ray in RAYS[source]:
                for destination in ray:
                    occupant = board[destination]
                    if occupant is None or pieces[occupant].owner != player:
                        return True
                    break
        else:
            for destination in NEIGHBOURS[source]:
                occupant = board[destination]
                if occupant is None or pieces[occupant].owner != player:
                    return True
    return False


def legal_actions(state: GameState) -> list[int]:
    """Legal actions for the acting player. A terminal state has none."""
    if state.terminal:
        return []
    return generate_actions_for_player(state, state.acting_player)


def legal_action_mask(state: GameState, actions: "list[int] | None" = None) -> np.ndarray:
    """Dense `uint8` legality mask of length 10,000.

    Built from the same action list that :func:`legal_actions` returns, so the
    two agree by construction. The consistency tests still compare them
    independently, since agreement is an explicit acceptance gate.
    """
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.uint8)
    if actions is None:
        actions = legal_actions(state)
    if actions:
        mask[np.asarray(actions, dtype=np.int64)] = 1
    return mask


def adjacent_attack_opportunities(
    state: GameState, player: int, every_piece: bool = False
) -> dict[int, list[int]]:
    """Legal adjacent attacks available to each of `player`'s pieces.

    Returns `piece_id -> [target_piece_id, ...]` ordered by the target's absolute
    board-square index, the deterministic ordering required by
    `08_internal_state_spec.md` section 11. Long Scout attacks are excluded
    because `06_observation_v2_127ch.md` section 10.3 defines the declined-attack
    opportunity in terms of orthogonal adjacency.

    The defender's type is never inspected: an attack is legal whatever it turns
    out to be. The attacker's is, because bombs and flags can't attack. Anything
    shown to the opponent must not depend on that, so `every_piece=True` lists
    bombs and flags too, as if they could. That is all a person at the board knows.
    """
    board = state.board
    pieces = state.pieces
    opportunities: dict[int, list[int]] = {}

    for record in state.pieces_of(player):
        if not record.alive:
            continue
        if record.true_type in IMMOVABLE_TYPES and not every_piece:
            continue
        targets: list[int] = []
        for destination in NEIGHBOURS[record.current_square]:
            occupant = board[destination]
            if occupant is not None and pieces[occupant].owner != player:
                targets.append(occupant)
        if targets:
            # NEIGHBOURS is already ascending by absolute square index, so the
            # target list inherits that ordering.
            opportunities[record.piece_id] = targets
    return opportunities
