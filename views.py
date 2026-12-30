"""Client payload construction, entirely from observer-safe engine products.

Every field the browser receives is built from one of four engine calls:

- :func:`public_board_view` - the position as this observer may see it;
- :func:`filter_events_for_observer` - the public event stream, for the log;
- :func:`legal_actions` - move targets, and only while the human is acting;
- :func:`build_public_view` - the deduction-ready summary, for the force trays.

One deliberate exception exists, and only after the game is over:
:func:`revealed_board` walks `state.pieces` directly so a finished game can be
reviewed with everything face up. It refuses to run on a live game.

Two callers now share this module: a single-player session, where the observer
is the one human, and a two-player LAN match, where there are two observers and
neither may be handed the other's view. :func:`observer_payload` is the single
place that turns a state into what one observer may see, so "who is asking" is
an argument rather than a property of the caller -- which is what keeps the two
modes from growing two different opinions about the information boundary.
"""

from stratego.engine.actions import decode_action
from stratego.engine.constants import (
    BLUE,
    NUM_PIECE_TYPES,
    PIECE_TYPE_NAMES,
    PLAYER_NAMES,
    RED,
    opponent_of,
)
from stratego.engine.coordinates import square_name
from stratego.engine.events import filter_events_for_observer, public_board_view
from stratego.engine.legal_moves import legal_actions, physically_possible_actions
from stratego.engine.pieces import piece_id_from_name
from stratego.engine.repetition_rules import repetition_vetoes
from stratego.engine.state import GameState
from stratego.evaluation.policy import build_public_view

from .catalog import REVEAL_LABELS, TERMINAL_LABELS


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------


def legal_move_map(state: GameState, observer: int) -> dict[str, list[int]]:
    """`{source square: [destination squares]}` for the acting human.

    Returns an empty map whenever it is not the observer's turn, so the client
    is never handed the opponent's options.
    """
    if state.terminal or state.acting_player != observer:
        return {}
    moves: dict[str, list[int]] = {}
    for action_id in legal_actions(state):
        source, destination = decode_action(action_id)
        moves.setdefault(str(source), []).append(destination)
    return moves


def blocked_move_map(state: GameState, observer: int) -> dict[str, dict[str, str]]:
    """`{source: {destination: reason}}` for moves the two new rules take away.

    Only so the page can say why a square isn't lit up. Both rules look at which
    piece moved where, never at what a piece is, so this tells the player nothing
    they couldn't work out from the board.
    """
    rules = state.rules
    if state.terminal or state.acting_player != observer:
        return {}
    if not (rules.two_square_rule_enabled or rules.continuous_chasing_rule_enabled):
        return {}
    possible = physically_possible_actions(state, observer)
    shuffling, chasing = repetition_vetoes(state, observer, possible)
    blocked: dict[str, dict[str, str]] = {}
    for reason, actions in (("chasing", chasing), ("shuffling", shuffling)):
        for action_id in actions:
            source, destination = decode_action(action_id)
            blocked.setdefault(str(source), {})[str(destination)] = reason
    return blocked


def last_move_payload(state: GameState) -> dict | None:
    """The most recent completed move, for the board's move trail."""
    if not state.recent_moves:
        return None
    move = state.recent_moves[-1]
    return {
        "ply": move.ply,
        "player": PLAYER_NAMES[move.player],
        "source": move.source,
        "destination": move.destination,
        "source_name": square_name(move.source),
        "destination_name": square_name(move.destination),
        "was_attack": move.destination_had_opponent,
    }


# ---------------------------------------------------------------------------
# Force trays
# ---------------------------------------------------------------------------


def _empty_counts() -> list[int]:
    return [0] * NUM_PIECE_TYPES


def force_payload(view) -> dict:
    """What each side still has, to the precision the observer is entitled to.

    Own side: exact, because a player always knows their own pieces.
    Opponent: split into pieces whose type has been legally revealed and the
    `unresolved` inventory - how many copies of each type are still
    unaccounted for. That second number is a public deduction, and is exactly
    the one `PublicView` exposes to the rule-based policies.
    """
    observer = view.observer
    opponent = opponent_of(observer)

    own_alive = _empty_counts()
    own_lost = _empty_counts()
    opponent_known_alive = _empty_counts()
    opponent_known_lost = _empty_counts()

    for piece in view.pieces:
        if piece.owner == observer:
            target = own_alive if piece.alive else own_lost
            target[piece.piece_type] += 1
        elif piece.known and piece.piece_type is not None:
            target = opponent_known_alive if piece.alive else opponent_known_lost
            target[piece.piece_type] += 1

    return {
        "own": {
            "player": PLAYER_NAMES[observer],
            "alive": own_alive,
            "lost": own_lost,
        },
        "opponent": {
            "player": PLAYER_NAMES[opponent],
            "known_alive": opponent_known_alive,
            "known_lost": opponent_known_lost,
            # Copies of each type the observer has not yet accounted for, alive
            # or dead. This is the tray a human actually reasons with.
            "unaccounted": list(view.unresolved_opponent_counts),
            "hidden_on_board": len(view.unresolved_opponent_piece_ids),
        },
    }


def exposed_squares(view) -> list[int]:
    """Squares holding your own pieces whose type the opponent has learned.

    You are entitled to know this: you watched the combat or the long Scout
    move that gave it away. `PublicView` already tracks it for the policies
    under `own_piece_ids_known_to_opponent`, so the browser reads the same
    field rather than re-deriving the reveal rules.
    """
    squares = []
    for piece_id in view.own_piece_ids_known_to_opponent:
        piece = view.piece(piece_id)
        if piece.alive and piece.square is not None:
            squares.append(piece.square)
    return squares


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------


def _piece_label(state: GameState, piece_name: str, observer: int) -> str:
    """Label a piece by type when the observer legally knows it, else by id."""
    record = state.pieces[piece_id_from_name(piece_name)]
    if record.known_to(observer):
        return PIECE_TYPE_NAMES[record.true_type].capitalize()
    return "unknown"


_COMBAT_PHRASING = {
    "attacker_survives": "attacker wins",
    "defender_survives": "defender holds",
    "both_removed": "both removed",
}


def _log_entry(state: GameState, event: dict, observer: int) -> dict | None:
    kind = event["event_type"]

    if kind == "move":
        piece = _piece_label(state, event["piece_id"], observer)
        source = square_name(event["source"])
        destination = square_name(event["destination"])
        arrow = "x" if event["is_attack"] else "-"
        detail = f"{piece}" if piece != "unknown" else "hidden piece"
        if event["distance"] > 1:
            detail += f", {event['distance']} squares"
        return {
            "ply": event["ply"],
            "kind": "move",
            "player": event["player"],
            "text": f"{source} {arrow} {destination}",
            "detail": detail,
            "source": event["source"],
            "destination": event["destination"],
        }

    if kind == "combat":
        attacker = event["attacker_type"].capitalize()
        defender = event["defender_type"].capitalize()
        outcome = _COMBAT_PHRASING.get(event["outcome"], event["outcome"])
        return {
            "ply": event["ply"],
            "kind": "combat",
            "player": None,
            "text": f"{attacker} attacks {defender}",
            "detail": "flag captured" if event["flag_captured"] else outcome,
        }

    if kind == "identity_reveal":
        reason = REVEAL_LABELS.get(event["reason"], event["reason"])
        return {
            "ply": event["ply"],
            "kind": "reveal",
            "player": event["owner"],
            "text": f"{event['owner'].capitalize()} piece revealed: {event['piece_type'].capitalize()}",
            "detail": f"via {reason}",
        }

    if kind == "behavior":
        return {
            "ply": event["ply"],
            "kind": "behavior",
            "player": None,
            "text": event["behavior_type"].replace("_", " "),
            "detail": f"{event['actor_piece_id']} -> {event['counterpart_piece_id']}",
        }

    if kind == "game_end":
        reason = TERMINAL_LABELS.get(event["terminal_reason"], event["terminal_reason"])
        headline = "Draw" if event["winner"] is None else f"{event['winner'].capitalize()} wins"
        return {
            "ply": event["ply"],
            "kind": "end",
            "player": event["winner"],
            "text": headline,
            "detail": f"{reason}, {event['total_moves']} plies",
        }

    return None


def log_payload(state: GameState, observer: int) -> list[dict]:
    """The full public event stream, rendered for reading."""
    entries = []
    for event in filter_events_for_observer(state.events, observer):
        entry = _log_entry(state, event, observer)
        if entry is not None:
            entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Post-game reveal
# ---------------------------------------------------------------------------


def revealed_board(state: GameState) -> list[dict]:
    """Every surviving piece's true type. Terminal games only.

    Guarded rather than trusted: a bug that called this mid-game would leak the
    whole position, so the guard is an assertion about the game, not about the
    caller.
    """
    if not state.terminal:
        raise PermissionError("the board may only be revealed once the game is over")
    return [
        {
            "square": record.current_square,
            "owner": PLAYER_NAMES[record.owner],
            "piece_type": PIECE_TYPE_NAMES[record.true_type],
        }
        for record in state.pieces
        if record.alive
    ]


# ---------------------------------------------------------------------------
# The whole payload
# ---------------------------------------------------------------------------


def observer_payload(state: GameState, observer: int) -> dict:
    """Everything one observer may be told about a position.

    Nothing in here depends on *why* the observer is watching, so both the
    single-player session and a LAN match seat get the identical treatment:
    the board as `public_board_view` renders it for them, the log as
    `filter_events_for_observer` filters it for them, and move targets only
    while they are the acting player.
    """
    # One decode of the observer-safe view, shared by the trays and the
    # exposure markers.
    view = build_public_view(state, observer)
    return {
        "observer": PLAYER_NAMES[observer],
        "opponent_player": PLAYER_NAMES[opponent_of(observer)],
        "rules": {
            "context": state.rules.context,
            "battleless_move_limit": state.rules.battleless_move_limit,
            "absolute_move_limit": state.rules.absolute_move_limit,
            "rules_version": state.rules.rules_version,
        },
        "board": public_board_view(state, observer),
        "your_turn": (not state.terminal) and state.acting_player == observer,
        "legal": legal_move_map(state, observer),
        "blocked": blocked_move_map(state, observer),
        "last_move": last_move_payload(state),
        "log": log_payload(state, observer),
        "force": force_payload(view),
        "exposed_squares": exposed_squares(view),
        "terminal_label": TERMINAL_LABELS.get(state.terminal_reason, state.terminal_reason),
        "reveal": revealed_board(state) if state.terminal else None,
    }


def game_payload(session) -> dict:
    """Serialise one single-player session for the browser."""
    payload = observer_payload(session.state, session.human_player)
    payload.update(
        {
            "mode": "solo",
            "game_id": session.game_id,
            "human_player": payload["observer"],
            "opponent": session.opponent_describe(),
            "can_undo": session.can_undo(),
            "setup_provenance": session.setup_provenance,
            "recording": session.recording(),
        }
    )
    return payload


def match_payload(match, seat) -> dict:
    """Serialise one LAN match for the seat the token named.

    The seat is the observer. The opponent appears only as the facts the other
    player is entitled to know about a person sitting across a table -- their
    chosen name, whether they have arranged their side, and whether they are
    still there. Their arrangement is not here, and neither is anything the
    engine has not already made public.
    """
    with match.lock:
        return _match_payload_locked(match, seat)


def _match_payload_locked(match, seat) -> dict:
    state = match.state
    payload = {
        "mode": "match",
        "match_id": match.match_id,
        "label": match.label,
        "version": match.version,
        "status": match.status(),
        "you": {
            "player": PLAYER_NAMES[seat.player],
            "name": seat.name,
            "ready": seat.ready,
            "is_host": match.host_player == seat.player,
        },
        "setup_provenance": {"human": seat.setup_provenance},
        "rules_key": match.rules_key,
    }

    opponent = match.opponent_seat(seat)
    payload["opponent"] = opponent.public() if opponent is not None else None
    payload["open_player"] = (
        PLAYER_NAMES[match.open_seat()] if match.open_seat() is not None else None
    )

    request = match.undo_request
    payload["undo_request"] = (
        None
        if request is None
        else {
            "by": PLAYER_NAMES[request["by"]],
            "by_name": request["by_name"],
            "mine": request["by"] == seat.player,
            "ply": request["ply"],
        }
    )
    payload["can_undo"] = match.can_request_undo(seat)

    if state is None:
        payload["game"] = None
        return payload

    payload["game"] = observer_payload(state, seat.player)
    return payload


# ---------------------------------------------------------------------------
# The spectator's view of a machine-versus-machine game
# ---------------------------------------------------------------------------


def spectator_board(state: GameState) -> dict:
    """Both armies face up, assembled out of the two observer-safe views.

    A spectator of two policies is entitled to everything, because there is no
    player to conceal anything from: `spectate.SpectateSession` holds two
    policies and no human seat, and nothing else reaches this function.

    Even so, nothing here reads `state.pieces`. A player always knows their own
    pieces, so red's own view already names every red piece and blue's names
    every blue one; merging the two by owner yields full information out of
    engine products that already exist. That keeps one privileged reader in this
    module -- `revealed_board`, still refusing to run on a live game -- rather
    than two.
    """
    views = {name: public_board_view(state, player) for player, name in
             ((RED, "red"), (BLUE, "blue"))}
    base = dict(views["red"])

    squares = []
    for index, square in enumerate(base["squares"]):
        piece = square.get("piece")
        if piece is None:
            squares.append(square)
            continue
        # Take the entry from the side that owns the piece: that is the side
        # whose own view names it.
        squares.append(views[piece["owner"]]["squares"][index])
    base["squares"] = squares

    # Same merge for the captured list: a side's own view names its own losses.
    captured = {name: view["captured"] for name, view in views.items()}
    base["captured"] = [
        captured[entry["owner"]][index]
        for index, entry in enumerate(base["captured"])
    ]

    base["observer"] = "spectator"
    return base


def spectator_log(state: GameState) -> list[dict]:
    """The public log with every piece named.

    Event categories are public to both players -- `filter_event_for_observer`
    whitelists fields and ignores the observer -- so the two per-observer logs
    differ only in whether a given piece is named or called concealed. They are
    therefore the same length, and taking the named label wherever one exists
    describes the same events a player saw, with the concealment lifted.
    """
    red, blue = log_payload(state, RED), log_payload(state, BLUE)
    merged = []
    for index, entry in enumerate(red):
        other = blue[index] if index < len(blue) else {}
        row = dict(entry)
        for field_name, value in other.items():
            # A concealed piece renders as a generic label; the other side's
            # copy of the same event carries the real one.
            if isinstance(value, str) and "hidden" in str(row.get(field_name, "")).lower():
                row[field_name] = value
        merged.append(row)
    return merged


def spectate_payload(session) -> dict:
    """Serialise one spectated game.

    Deliberately the same *shape* as :func:`observer_payload` so the browser
    renders it with the board, trays and log it already has: `legal` is empty
    and `your_turn` is false because nobody is being invited to move.
    """
    state = session.state
    return {
        "mode": "watch",
        "game_id": session.game_id,
        "observer": "spectator",
        "opponent_player": None,
        "rules": {
            "context": state.rules.context,
            "battleless_move_limit": state.rules.battleless_move_limit,
            "absolute_move_limit": state.rules.absolute_move_limit,
            "rules_version": state.rules.rules_version,
        },
        "board": spectator_board(state),
        "your_turn": False,
        "legal": {},
        "last_move": last_move_payload(state),
        "log": spectator_log(state),
        # Both sides get a force panel; a watcher has no "own" army.
        "forces": {
            "red": force_payload(build_public_view(state, RED)),
            "blue": force_payload(build_public_view(state, BLUE)),
        },
        "force": force_payload(build_public_view(state, RED)),
        "exposed_squares": [],
        "terminal_label": TERMINAL_LABELS.get(state.terminal_reason, state.terminal_reason),
        "reveal": revealed_board(state) if state.terminal else None,
        "red": session.describe(RED),
        "blue": session.describe(BLUE),
        "acting_player": PLAYER_NAMES[state.acting_player],
        "ply": state.total_moves,
        "moves": list(session.moves),
        "engagements": list(session.engagements),
        "finished": state.terminal,
        "setup_provenance": session.setup_provenance,
    }
