"""Two humans, two devices, one engine: a match played across a local network.

This is the same relationship to `stratego.engine` that :mod:`webapp2.session`
has -- it owns no rule. It holds a `GameState`, calls `apply_action` for
whichever player is acting, and uses `create_snapshot` / `restore_snapshot`
for takeback. What it adds is a *second observer*, and that changes exactly one
thing that matters: there are now two untrusted clients instead of one, and
each of them may only ever be told what the engine says that player may see.

Seats and secrets
-----------------
A match has two seats, one per colour. Claiming a seat mints a
`secrets.token_urlsafe` bearer token, and every request that reads a position
or moves a piece must present it in the ``X-Match-Token`` header. The token is
what binds a request to an *observer*, so:

- the position, the log and the force trays are always built for the seat the
  token names, never for "the requester";
- move targets come from `legal_actions` only while that seat is acting;
- a setup is validated when it arrives and then never leaves the server -- the
  opponent's arrangement is not in any payload the other seat can fetch.

The token travels in a header rather than the query string on purpose: the
request line is echoed to stderr by the access log, and a bearer token has no
business being written there.

Nothing here authenticates a *person*. Anyone who holds a seat token holds that
seat, and anyone on the network can open the lobby and claim a free seat. That
is the intended trust model for a game on a home network, and it is the reason
the server still refuses to bind a public interface without being told to.

Presence and change
-------------------
Each seat records when it was last heard from, so the other player can be told
"waiting" versus "away" instead of staring at an unexplained pause. Every
mutation bumps `version` and notifies a `threading.Condition`, which is what
lets a client hold one long-poll open instead of asking again every second.
"""

import secrets
import threading
import time
from dataclasses import dataclass, field

from stratego.engine.actions import encode_action
from stratego.engine.constants import PLAYER_NAMES, RulesConfig, opponent_of
from stratego.engine.snapshot import create_snapshot, restore_snapshot
from stratego.engine.state import GameState, create_game
from stratego.engine.transition import IllegalActionError, TerminalStateError, apply_action

from .bomb_fix import FIXED, rules_with_hint

#: Join codes are read off one screen and typed into another, so the alphabet
#: drops the glyphs that get confused doing that: I/1, O/0.
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 6

#: How long a seat may be silent before the other player is told it is away.
#: Comfortably longer than one long-poll cycle, so an idle-but-connected client
#: is never reported as gone.
PRESENCE_GRACE = 45.0

#: How long a seat must have been silent before somebody may sit back down in
#: it. This is the answer to a browser that discarded its tab: the arrangement
#: and the position are still on the board, so the seat has to be re-enterable
#: or the game is simply lost. Well past `PRESENCE_GRACE`, so "away" and
#: "abandoned" are visibly different states rather than the same one.
RECLAIM_AFTER = 90.0

#: A match nobody has touched for this long is reaped. Long enough to survive a
#: phone locking its screen mid-game, short enough that abandoned lobbies do
#: not accumulate.
IDLE_TIMEOUT = 1800.0

#: An unclaimed lobby entry expires sooner than a live game.
OPEN_TIMEOUT = 600.0

#: Takeback depth. One snapshot per ply here, not per round trip, because in a
#: two-player game each ply belongs to a different person.
UNDO_DEPTH = 60

#: Longest a state request may block waiting for the position to change.
#: Bounded well under the usual 60s proxy/browser idle limits.
MAX_WAIT_SECONDS = 25.0


class MatchError(RuntimeError):
    """A request that is wrong about the match, not about the rules."""


class MatchAuthError(MatchError):
    """A request that presented no seat token, or the wrong one."""


# ---------------------------------------------------------------------------
# Seats
# ---------------------------------------------------------------------------


@dataclass
class Seat:
    """One player's place in a match.

    `setup` is the validated 40-tuple this player arranged. It is held here and
    handed to `create_game`; it is never serialised to either client.
    """

    player: int
    token: str
    name: str
    setup: "tuple[int, ...] | None" = None
    setup_provenance: dict = field(default_factory=dict)
    joined_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    left: bool = False

    @property
    def ready(self) -> bool:
        return self.setup is not None

    def present(self, now: "float | None" = None) -> bool:
        if self.left:
            return False
        return (now or time.monotonic()) - self.last_seen <= PRESENCE_GRACE

    def silent_for(self, now: "float | None" = None) -> float:
        return (now or time.monotonic()) - self.last_seen

    def reclaimable(self, now: "float | None" = None) -> bool:
        """True once nobody is answering for this seat any more."""
        return self.left or self.silent_for(now) > RECLAIM_AFTER

    def public(self, now: "float | None" = None) -> dict:
        """What the *other* seat may be told about this one."""
        now = now or time.monotonic()
        return {
            "player": PLAYER_NAMES[self.player],
            "name": self.name,
            "ready": self.ready,
            "present": self.present(now),
            "left": self.left,
            "reclaimable": self.reclaimable(now),
            "silent_seconds": round(self.silent_for(now), 1),
        }


# ---------------------------------------------------------------------------
# The match
# ---------------------------------------------------------------------------


class Match:
    """One game between two seats, with a change counter clients can wait on."""

    def __init__(self, match_id: str, label: str, rules_key: str, rules: RulesConfig) -> None:
        self.match_id = match_id
        self.label = label
        self.rules_key = rules_key
        self.rules = rules
        self.created_at = time.monotonic()
        self.state: "GameState | None" = None
        self.version = 1
        self.undo_request: "dict | None" = None
        self.host_player: "int | None" = None
        self.seats: "dict[int, Seat]" = {}
        self._undo: list = []
        # One condition doubles as the match mutex. Re-entrant so a public
        # method that already holds it can call another.
        self._changed = threading.Condition(threading.RLock())

    # -- identity ----------------------------------------------------------

    @property
    def lock(self):
        """The match mutex, so a caller can read several facts as one instant.

        `views.match_payload` needs this: the version number it tells a client
        to wait on has to describe the position it is sent with. Read them
        apart and a client can be handed version N alongside the board from
        N+1, then wait for a change that has already happened.
        """
        return self._changed

    def status(self) -> str:
        with self._changed:
            if self.state is not None:
                if self.state.terminal:
                    return "finished"
                if any(seat.left for seat in self.seats.values()):
                    return "abandoned"
                return "playing"
            if any(seat.left for seat in self.seats.values()):
                return "abandoned"
            if len(self.seats) < 2:
                return "open"
            return "arranging"

    def summary(self) -> dict:
        """The lobby entry. Carries no token, no setup and no position."""
        with self._changed:
            now = time.monotonic()
            host = self.seats.get(self.host_player) if self.host_player is not None else None
            open_seat = self.open_seat()
            return {
                "match_id": self.match_id,
                "label": self.label,
                "status": self.status(),
                "rules": self.rules_key,
                "battleless_move_limit": self.rules.battleless_move_limit,
                "host_name": host.name if host else "",
                "host_player": PLAYER_NAMES[self.host_player] if self.host_player is not None else None,
                "open_player": PLAYER_NAMES[open_seat] if open_seat is not None else None,
                "reclaim_player": (
                    PLAYER_NAMES[reclaim] if (reclaim := self.reclaim_player()) is not None
                    else None
                ),
                "players": [seat.public(now) for seat in self.seats.values()],
                "age_seconds": round(now - self.created_at, 1),
            }

    def reclaim_player(self) -> "int | None":
        """The one seat somebody could usefully sit back down in.

        Only offered while the *other* seat is still answering. A match both
        players have walked away from is not a game anybody can rejoin -- there
        would be nobody on the far side of it -- so it is left to expire rather
        than advertised as an opportunity.
        """
        with self._changed:
            now = time.monotonic()
            if len(self.seats) < 2:
                return None
            for player, seat in self.seats.items():
                other = self.seats.get(opponent_of(player))
                if seat.reclaimable(now) and other is not None and other.present(now):
                    return player
            return None

    def anyone_present(self) -> bool:
        with self._changed:
            now = time.monotonic()
            return any(seat.present(now) for seat in self.seats.values())

    def open_seat(self) -> "int | None":
        with self._changed:
            for player in (0, 1):
                if player not in self.seats:
                    return player
            return None

    # -- change notification ----------------------------------------------

    def _bump(self) -> None:
        """Record that something a client can see has changed."""
        with self._changed:
            self.version += 1
            self._changed.notify_all()

    def wait_for_change(self, since: int, timeout: float) -> None:
        """Block until `version` moves past `since`, or the timeout expires."""
        timeout = max(0.0, min(float(timeout), MAX_WAIT_SECONDS))
        if timeout == 0.0:
            return
        with self._changed:
            self._changed.wait_for(lambda: self.version > since, timeout=timeout)

    # -- seats -------------------------------------------------------------

    def claim(self, name: str, player: "int | None" = None, host: bool = False) -> Seat:
        """Take a free seat and mint its token."""
        with self._changed:
            if player is None:
                player = self.open_seat()
                if player is None:
                    raise MatchError(f"match {self.match_id} already has two players")
            elif player in self.seats:
                raise MatchError(
                    f"{PLAYER_NAMES[player]} is already taken in match {self.match_id}"
                )
            if self.state is not None:
                raise MatchError("that match has already started")
            seat = Seat(player=player, token=secrets.token_urlsafe(24), name=name)
            self.seats[player] = seat
            if host or self.host_player is None:
                self.host_player = player
            self._bump()
            return seat

    def reseat(self, player: int, name: str) -> Seat:
        """Hand an abandoned seat to whoever is asking for it.

        The arrangement, the position and the takeback stack all stay exactly
        where they are; the only thing that changes is the credential, so the
        game continues from the move it was waiting on. Minting a new token
        also retires the old one, which means an original client that wakes up
        later gets a clean "not your seat" instead of two browsers quietly
        sharing one player.

        This is, unavoidably, also the way anyone on the network can take over
        a seat whose owner stopped answering. That is why it needs a long
        silence first, and why the interface says whose seat it is and how long
        they have been gone rather than offering an anonymous "join".
        """
        with self._changed:
            seat = self.seats.get(player)
            if seat is None:
                raise MatchError(f"there is no {PLAYER_NAMES[player]} seat to take over")
            if not seat.reclaimable():
                raise MatchError(
                    f"{seat.name} is still connected, so that seat is not free to take over"
                )
            other = self.seats.get(opponent_of(player))
            if other is None or not other.present():
                raise MatchError(
                    "nobody is waiting on the other side of that match, so there is "
                    "nothing to sit down to"
                )
            seat.token = secrets.token_urlsafe(24)
            seat.name = name
            seat.left = False
            seat.last_seen = time.monotonic()
            self._bump()
            return seat

    def seat_for(self, token: "str | None") -> Seat:
        """Resolve a bearer token to its seat, in constant time per candidate."""
        if not token:
            raise MatchAuthError("this request needs the seat token from your join")
        with self._changed:
            for seat in self.seats.values():
                if secrets.compare_digest(seat.token, token):
                    return seat
        raise MatchAuthError("that seat token does not belong to this match")

    def touch(self, seat: Seat) -> None:
        """Record that this seat is still there.

        Deliberately does *not* bump the version: presence is read from the
        payload a poll is already returning, and bumping here would wake the
        other seat's long poll on every heartbeat and turn the whole scheme
        back into busy polling.
        """
        with self._changed:
            was_absent = not seat.present()
            seat.last_seen = time.monotonic()
            # Coming *back* is worth telling the other player about.
            if was_absent:
                self._bump()

    def opponent_seat(self, seat: Seat) -> "Seat | None":
        with self._changed:
            return self.seats.get(opponent_of(seat.player))

    def idle_seconds(self) -> float:
        with self._changed:
            if not self.seats:
                return time.monotonic() - self.created_at
            newest = max(seat.last_seen for seat in self.seats.values())
            return time.monotonic() - newest

    def expired(self) -> bool:
        limit = IDLE_TIMEOUT if self.state is not None else OPEN_TIMEOUT
        return self.idle_seconds() > limit

    # -- arranging ---------------------------------------------------------

    def submit_setup(self, seat: Seat, setup, provenance: dict) -> None:
        """Accept one player's arrangement, and start the game once both are in."""
        with self._changed:
            if self.state is not None:
                raise MatchError("the game has already started")
            if seat.left:
                raise MatchError("you have left this match")
            seat.setup = tuple(setup)
            seat.setup_provenance = provenance or {}
            self._bump()
            self._start_if_ready()

    def _start_if_ready(self) -> None:
        with self._changed:
            if self.state is not None or len(self.seats) < 2:
                return
            if not all(seat.ready for seat in self.seats.values()):
                return
            self.state = create_game(
                self.seats[0].setup,
                self.seats[1].setup,
                # The fixed notes keep the move log from giving away bombs.
                rules=rules_with_hint(self.rules, FIXED),
                game_id=self.match_id,
            )
            self._bump()

    # -- play --------------------------------------------------------------

    def move(self, seat: Seat, source: int, destination: int) -> None:
        """Apply one move for this seat.

        Legality is not pre-checked. `apply_action` is the authority and raises
        `IllegalActionError` naming the action while leaving the state
        untouched; a second opinion here could only drift from it.
        """
        with self._changed:
            if self.state is None:
                raise MatchError("the game has not started yet")
            if self.state.terminal:
                raise TerminalStateError(
                    f"this game is already over ({self.state.terminal_reason})"
                )
            if self.state.acting_player != seat.player:
                raise MatchError("it is not your turn")

            self._push_undo(seat.player)
            try:
                apply_action(self.state, encode_action(source, destination))
            except (IllegalActionError, ValueError):
                # Nothing was applied, so the snapshot must not survive as a
                # takeback for a move that never happened.
                self._undo.pop()
                raise
            # A move answers any outstanding takeback question by playing on.
            self.undo_request = None
            self._bump()

    # -- takeback ----------------------------------------------------------

    def _push_undo(self, player: int) -> None:
        self._undo.append((player, create_snapshot(self.state, include_history=True)))
        if len(self._undo) > UNDO_DEPTH:
            self._undo.pop(0)

    def can_request_undo(self, seat: Seat) -> bool:
        """True when the last ply on the board is this seat's to ask back.

        One ply, and only your own. A takeback that reached across the
        opponent's reply would be a request to unplay *their* move, which is
        not a thing one player may ask for alone.
        """
        with self._changed:
            if self.state is None or self.state.terminal or not self._undo:
                return False
            if self.undo_request is not None:
                return False
            return self._undo[-1][0] == seat.player

    def request_undo(self, seat: Seat) -> None:
        with self._changed:
            if not self.can_request_undo(seat):
                raise MatchError("there is no move of yours to ask back")
            opponent = self.opponent_seat(seat)
            if opponent is None or opponent.left:
                raise MatchError("there is nobody here to agree to a takeback")
            self.undo_request = {
                "by": seat.player,
                "by_name": seat.name,
                "ply": self.state.total_moves,
            }
            self._bump()

    def respond_undo(self, seat: Seat, accept: bool) -> bool:
        """Answer the pending request. Only the *other* seat may answer it."""
        with self._changed:
            request = self.undo_request
            if request is None:
                raise MatchError("there is no takeback to answer")
            if request["by"] == seat.player:
                raise MatchError("your opponent is the one who answers that")
            self.undo_request = None
            if not accept or not self._undo:
                self._bump()
                return False
            player, snapshot = self._undo.pop()
            if player != request["by"]:  # pragma: no cover - a move would have cleared it
                self._undo.append((player, snapshot))
                self._bump()
                return False
            self.state = restore_snapshot(snapshot)
            self._bump()
            return True

    def cancel_undo(self, seat: Seat) -> None:
        """Withdraw your own pending request."""
        with self._changed:
            if self.undo_request is None:
                return
            if self.undo_request["by"] != seat.player:
                raise MatchError("that request is not yours to withdraw")
            self.undo_request = None
            self._bump()

    # -- leaving -----------------------------------------------------------

    def everyone_left(self) -> bool:
        with self._changed:
            return bool(self.seats) and all(seat.left for seat in self.seats.values())

    def leave(self, seat: Seat) -> None:
        """Give up the seat.

        This does not decide the game. The engine is the only thing that says
        who won, and a browser-side "I quit" would be a second opinion about
        that -- so the other player is told the seat is empty and the position
        is left exactly as it stands.
        """
        with self._changed:
            seat.left = True
            if self.undo_request is not None and self.undo_request["by"] == seat.player:
                self.undo_request = None
            self._bump()


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class MatchStore:
    """In-memory match table: unique join codes, capacity cap, idle reaping."""

    def __init__(self, capacity: int = 32) -> None:
        self._matches: "dict[str, Match]" = {}
        self._capacity = capacity
        self._lock = threading.Lock()

    # -- ids ---------------------------------------------------------------

    @staticmethod
    def normalise(match_id: str) -> str:
        return str(match_id).strip().upper()

    def _mint_code(self) -> str:
        for _ in range(64):
            code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
            if code not in self._matches:
                return code
        raise MatchError("could not allocate a join code; too many matches")

    # -- lifecycle ---------------------------------------------------------

    def create(
        self,
        *,
        label: str,
        rules_key: str,
        rules: RulesConfig,
        host_player: int,
        host_name: str,
    ) -> "tuple[Match, Seat]":
        with self._lock:
            self._reap_locked()
            if len(self._matches) >= self._capacity:
                raise MatchError(
                    f"there are already {self._capacity} matches on this server; "
                    "finish or abandon one first"
                )
            match = Match(self._mint_code(), label, rules_key, rules)
            self._matches[match.match_id] = match
        seat = match.claim(host_name, player=host_player, host=True)
        return match, seat

    def get(self, match_id: str) -> Match:
        match = self._matches.get(self.normalise(match_id))
        if match is None:
            raise MatchError(
                f"no match with code {self.normalise(match_id)!r}; "
                "it may have finished or expired"
            )
        return match

    def drop(self, match_id: str) -> None:
        with self._lock:
            self._matches.pop(self.normalise(match_id), None)

    def open_matches(self) -> "list[dict]":
        """Lobby listing: joinable matches first, then the ones in progress."""
        with self._lock:
            self._reap_locked()
            matches = list(self._matches.values())
        rank = {"open": 0, "abandoned": 1, "arranging": 2, "playing": 3}
        # Only matches somebody can act on. A finished game cannot be joined,
        # taken over or continued; a match both players have walked away from
        # has nobody on either side of it. Both simply expire, and their own
        # players keep reading them through their own tokens either way.
        summaries = [
            match.summary()
            for match in matches
            if match.status() != "finished" and match.anyone_present()
        ]
        summaries.sort(key=lambda entry: (rank.get(entry["status"], 9), entry["age_seconds"]))
        return summaries

    # -- reaping -----------------------------------------------------------

    def _reap_locked(self) -> None:
        for match_id, match in list(self._matches.items()):
            if match.expired():
                del self._matches[match_id]

    def reap(self) -> None:
        with self._lock:
            self._reap_locked()
