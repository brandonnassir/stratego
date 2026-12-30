"""Two catalogued opponents playing each other, watched from outside the game.

A spectated game has no human seat. Nobody is choosing moves, so there is
nobody to conceal a position from -- which is the whole reason this mode may
show both armies face up while a live solo game may not. That is an invariant
of this module, not a preference: :class:`SpectateSession` holds two policies
and no `human_player`, and `views.spectator_board` is only ever reachable
through one.

What this module does not do
----------------------------
It does not decide moves. `opponents.OpponentSeat` is the one place that asks an
AI for a move, and both this mode and a human's solo game use it, so a spectated
game and a played game cannot grow two different opinions about how an opponent
is consulted. Each side keeps its own copy of the board, so a version trained
before the bomb fix and one trained after it can play each other fairly.

It does not play in the background. A request advances the game by a bounded
number of plies and returns; the browser asks for more when it wants more. A
server thread quietly playing thousands of plies would burn a core on a game
nobody is watching any more, and these snapshots run long -- games between two
early checkpoints reach roughly 1,800 plies, most of it manoeuvring.
"""

import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field

from stratego.engine.actions import decode_action
from stratego.engine.constants import BLUE, PLAYER_NAMES, RED, RulesConfig
from stratego.engine.state import GameState, create_game
from stratego.engine.transition import apply_action
from stratego.evaluation.policy import Policy

from .bomb_fix import FIXED, rules_with_hint
from .neural import build_opponent_policy
from .opponents import OpponentSeat

#: Plies one `advance` request may play. The browser paces playback by asking
#: repeatedly; this bound is what keeps a single request from occupying a
#: server thread for a whole 1,800-ply game.
MAX_ADVANCE_PLIES = 120

#: One request stops asking for more moves after this long.
ADVANCE_SECONDS = 0.5

#: Move records kept for the client's engagement list. A full 1,800-ply history
#: is a megabyte of JSON on every poll, and the interesting rows are combats,
#: which are kept separately and never trimmed.
MOVE_TAIL = 40


class SpectateError(RuntimeError):
    """Raised for a request that is wrong about the spectated game."""


@dataclass
class SpectateSession:
    """One machine-versus-machine game, advanced on request."""

    game_id: str
    state: GameState
    policies: dict
    seats: dict
    setup_provenance: dict = field(default_factory=dict)
    #: Recent plies, for the move ticker.
    moves: list = field(default_factory=list)
    #: Every combat, for the engagement list. Kept whole: there are tens of
    #: these in a game where there are thousands of moves, and they are the
    #: only plies a watcher actually wants to find again.
    engagements: list = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    # -- identity ----------------------------------------------------------

    def describe(self, player: int) -> dict:
        from .catalog import opponent_card

        policy = self.policies[player]
        return {
            "policy_id": policy.policy_id,
            "name": opponent_card(policy.policy_id, policy.policy_version)["name"],
            "policy_version": policy.policy_version,
            "description": policy.description,
            "stochastic": policy.stochastic,
            "plays": PLAYER_NAMES[player],
        }

    # -- play --------------------------------------------------------------

    def advance(self, plies: int) -> dict:
        """Play up to `plies` plies and report what happened.

        Bounded three times: by the caller's request, by `MAX_ADVANCE_PLIES`,
        and by `ADVANCE_SECONDS`, so two AIs that look ahead still show each
        move as it comes. A terminal game returns immediately with `played: 0` rather than raising,
        because "the game ended while you were asking for more" is an ordinary
        outcome of playback, not a client error.
        """
        wanted = max(1, min(int(plies), MAX_ADVANCE_PLIES))
        played = 0
        with self._lock:
            until = time.monotonic() + ADVANCE_SECONDS
            for _ in range(wanted):
                if self.state.terminal or (played and time.monotonic() > until):
                    break
                player = self.state.acting_player
                action_id, legal, _seconds = self.seats[player].choose(self.state)
                events = apply_action(self.state, action_id, legal)
                played += 1
                self._record(player, action_id, events)
        return {"played": played, "terminal": self.state.terminal}

    def _record(self, player: int, action_id: int, events: list) -> None:
        source, destination = decode_action(action_id)
        combat = [
            {
                "attacker": event["attacker_type"],
                "defender": event["defender_type"],
                "outcome": event["outcome"],
                "flag_captured": bool(event.get("flag_captured")),
            }
            for event in events
            if event.get("event_type") == "combat"
        ]
        entry = {
            "ply": self.state.total_moves,
            "player": PLAYER_NAMES[player],
            "source": source,
            "destination": destination,
            "combat": combat,
        }
        self.moves.append(entry)
        if len(self.moves) > MOVE_TAIL:
            self.moves.pop(0)
        if combat:
            self.engagements.append(entry)


class SpectateStore:
    """In-memory table of spectated games, oldest evicted first.

    Smaller than the human session table on purpose: each of these holds *two*
    policies, and a checkpoint-backed one carries a loaded network.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._sessions: dict[str, SpectateSession] = {}
        self._capacity = capacity
        self._lock = threading.Lock()
        self._seed_counter = itertools.count(1)

    def create(
        self,
        *,
        red_setup,
        blue_setup,
        red_policy_id: str,
        blue_policy_id: str,
        rules: RulesConfig,
        setup_provenance: dict | None = None,
    ) -> SpectateSession:
        if red_policy_id == blue_policy_id:
            # Two identical greedy policies from the same position play one
            # fixed game, and the result says nothing about either. Refusing is
            # more useful than serving a game whose outcome is an artifact.
            raise SpectateError(
                "pick two different opponents; the same policy on both sides of "
                "one position plays a single predetermined game"
            )
        game_id = uuid.uuid4().hex[:12]
        state = create_game(
            red_setup, blue_setup, rules=rules_with_hint(rules, FIXED), game_id=game_id
        )
        policies = {
            RED: build_opponent_policy(red_policy_id),
            BLUE: build_opponent_policy(blue_policy_id),
        }
        session = SpectateSession(
            game_id=game_id,
            state=state,
            policies=policies,
            seats={
                player: OpponentSeat(
                    policy,
                    game_id=game_id,
                    red_setup=red_setup,
                    blue_setup=blue_setup,
                    rules=rules,
                    policy_seed=next(self._seed_counter) * 7919,
                )
                for player, policy in policies.items()
            },
            setup_provenance=setup_provenance or {},
        )
        with self._lock:
            while len(self._sessions) >= self._capacity:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[game_id] = session
        return session

    def get(self, game_id: str) -> SpectateSession:
        session = self._sessions.get(game_id)
        if session is None:
            raise SpectateError(f"unknown spectated game {game_id!r}; it may have expired")
        return session

    def drop(self, game_id: str) -> None:
        with self._lock:
            self._sessions.pop(game_id, None)
