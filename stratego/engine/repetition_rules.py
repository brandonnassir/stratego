"""The two competitive repetition rules of `stratego_project_v2`.

Both rules come from Appendix A of arXiv 2511.07312. They are off in
`stratego_project_v1`, which is unchanged; nothing in this module runs unless a
game's `RulesConfig` enables them.

Two-square rule
---------------
A piece may not cross the same boundary between two squares on more than three
consecutive turns of its owner (`TWO_SQUARE_LIMIT`). Only ordinary moves count:
an attack is never forbidden, and an attack breaks the run. A Scout's long move
crosses every boundary along its path, and each of them counts.

Continuous-chasing rule
-----------------------
A *threat* is a move after which the moved piece stands next to an opponent
piece. An *evade* is a move that takes a piece the previous move threatened
away from the piece that threatened it. These are the engine's existing
behavioural events (`behavior.py`; `06_observation_v2_127ch.md` section 10), so
the code base holds one definition of each. A *chase* is an unbroken sequence of
alternating threats and evades, and the player making the threats is the
chaser. While a chase is on, the chaser may not make a threat that produces a
position already seen during the chase, unless the threat moves the piece that
made the chaser's previous threat straight back to the square it came from.
That return move is still subject to the two-square rule.

Any piece may make the threats and any threatened piece may evade: a chase is
not tied to one pursuer, so a player cannot dodge the rule by alternating two
chasing pieces. A *position* is which piece stands on which square, plus whose
turn it is. It is keyed by piece identity, never by hidden piece type, so a
legal-move list never depends on information its player may not see. Each
player can be the chaser in at most one chase at a time, and both players can
be chasing at once when each threat is also an evade.

State
-----
`GameState.chase_positions[player]` holds the positions produced by `player`'s
threats during their current chase (`None` when they are not chasing), and
`GameState.chase_last_threat[player]` the `(piece_id, origin square)` of their
latest threat. The two-square rule needs no new state: the 16-ply
`recent_moves` window already holds each player's last three moves.
"""

from functools import lru_cache

from .actions import decode_action
from .constants import BOARD_COLUMNS, NUM_SQUARES, TWO_SQUARE_LIMIT, opponent_of
from .coordinates import NEIGHBOURS
from .state import GameState

TWO_SQUARE = "two_square"
CHASING = "chasing"


@lru_cache(maxsize=None)
def boundaries_crossed(source: int, destination: int) -> frozenset:
    """Every boundary between adjacent squares that a straight move crosses.

    A boundary is the pair `(lower square, higher square)`.
    """
    source_row, source_column = divmod(source, BOARD_COLUMNS)
    destination_row, destination_column = divmod(destination, BOARD_COLUMNS)
    if source_row == destination_row and source_column != destination_column:
        step = 1 if destination_column > source_column else -1
    elif source_column == destination_column and source_row != destination_row:
        step = BOARD_COLUMNS if destination_row > source_row else -BOARD_COLUMNS
    else:
        raise ValueError(f"not a straight move: {source} -> {destination}")
    crossed = []
    square = source
    while square != destination:
        following = square + step
        crossed.append((min(square, following), max(square, following)))
        square = following
    return frozenset(crossed)


def two_square_forbidden(state: GameState, player: int, actions: "list[int]") -> set[int]:
    """Actions in `actions` that the two-square rule forbids `player` next turn."""
    own_moves = []
    for move in reversed(state.recent_moves):
        if move.player == player:
            own_moves.append(move)
            if len(own_moves) == TWO_SQUARE_LIMIT:
                break
    if len(own_moves) < TWO_SQUARE_LIMIT:
        return set()

    piece_id = own_moves[0].piece_id
    for move in own_moves:
        # The run needs the same piece on each of the last three turns, and an
        # attack anywhere in it breaks the run.
        if move.piece_id != piece_id or move.destination_had_opponent:
            return set()

    common = boundaries_crossed(own_moves[0].source, own_moves[0].destination)
    for move in own_moves[1:]:
        common = common & boundaries_crossed(move.source, move.destination)
        if not common:
            return set()

    piece = state.pieces[piece_id]
    if not piece.alive:
        return set()
    origin = piece.current_square
    board = state.board
    forbidden = set()
    for action in actions:
        source, destination = decode_action(action)
        if source != origin or board[destination] is not None:
            # Another piece, or an attack: never forbidden.
            continue
        if boundaries_crossed(source, destination) & common:
            forbidden.add(action)
    return forbidden


def _board_cells(state: GameState) -> bytearray:
    """The board as 100 bytes of `piece_id + 1` (0 = empty), plus a turn byte."""
    cells = bytearray(NUM_SQUARES + 1)
    for square, occupant in enumerate(state.board):
        if occupant is not None:
            cells[square] = occupant + 1
    return cells


def position_key(state: GameState, side_to_move: int) -> bytes:
    """Which piece stands on which square, plus whose turn it is."""
    cells = _board_cells(state)
    cells[NUM_SQUARES] = side_to_move
    return bytes(cells)


def chasing_forbidden(state: GameState, player: int, actions: "list[int]") -> set[int]:
    """Actions in `actions` that the continuous-chasing rule forbids `player`."""
    seen = state.chase_positions[player]
    if not seen:
        return set()
    opponent = opponent_of(player)
    last_threat = state.chase_last_threat[player]
    board = state.board
    pieces = state.pieces
    base = _board_cells(state)
    base[NUM_SQUARES] = opponent

    forbidden = set()
    for action in actions:
        source, destination = decode_action(action)
        if board[destination] is not None:
            # An attack changes the material, so its position cannot repeat.
            continue
        is_threat = False
        for neighbour in NEIGHBOURS[destination]:
            occupant = board[neighbour]
            if occupant is not None and pieces[occupant].owner == opponent:
                is_threat = True
                break
        if not is_threat:
            continue
        mover_id = board[source]
        if last_threat is not None and last_threat == (mover_id, destination):
            # The return move to the square the piece left on the chaser's
            # previous turn is always allowed by this rule.
            continue
        cells = bytearray(base)
        cells[source] = 0
        cells[destination] = mover_id + 1
        if bytes(cells) in seen:
            forbidden.add(action)
    return forbidden


def repetition_vetoes(
    state: GameState, player: int, actions: "list[int]"
) -> tuple[set[int], set[int]]:
    """`(two-square vetoes, chasing vetoes)` among `actions` for `player`.

    Valid for the player about to move. The two sets can overlap.
    """
    rules = state.rules
    two_square = (
        two_square_forbidden(state, player, actions) if rules.two_square_rule_enabled else set()
    )
    chasing = (
        chasing_forbidden(state, player, actions)
        if rules.continuous_chasing_rule_enabled
        else set()
    )
    return two_square, chasing


def update_chase_state(
    state: GameState,
    player: int,
    mover_id: int,
    source: int,
    *,
    is_threat: bool,
    is_evade: bool,
) -> None:
    """Advance both players' chase bookkeeping after `player`'s move.

    Called by `apply_action` once the move has fully resolved, before the
    terminal check, so the next player's legal moves already reflect it.
    """
    opponent = opponent_of(player)
    # The opponent's chase survives only if this move evaded their threat.
    if state.chase_positions[opponent] is not None and not is_evade:
        state.chase_positions[opponent] = None
        state.chase_last_threat[opponent] = None
    # The mover's own chase continues, or a new one starts, only with a threat.
    if is_threat:
        key = position_key(state, side_to_move=opponent)
        seen = state.chase_positions[player]
        state.chase_positions[player] = frozenset((key,)) if seen is None else seen | {key}
        state.chase_last_threat[player] = (mover_id, source)
    else:
        state.chase_positions[player] = None
        state.chase_last_threat[player] = None
