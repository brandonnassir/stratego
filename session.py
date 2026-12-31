"""One game against the AI: the official board, the AI's seat, and take-backs.

The session owns nothing the engine owns. It holds the official `GameState`,
calls `apply_action` for both sides, and asks the AI for its moves through
`opponents.OpponentSeat`.

The official board always writes the fixed "could have attacked" notes (see
`bomb_fix.py`), so the move log in the browser can't give away a bomb. What the
AI reads is decided separately, by its seat.

When a game ends it is handed to `recorder.py` before the browser even hears
that it is over. The first ending is the one that counts: taking back a move
after that turns the rest into practice that isn't saved again.
"""

import itertools
import threading
import time
import uuid

from stratego.engine.actions import encode_action
from stratego.engine.constants import BLUE, PLAYER_NAMES, RED, RulesConfig, opponent_of
from stratego.engine.snapshot import create_snapshot, restore_snapshot
from stratego.engine.state import create_game
from stratego.engine.transition import IllegalActionError, TerminalStateError, apply_action

from .bomb_fix import FIXED, rules_with_hint
from .opponents import OpponentSeat
from .recorder import GameFolder, SaveError, now, reasons_not_to_count

#: How many takebacks a session keeps. Each snapshot is a few tens of kilobytes.
UNDO_DEPTH = 40

#: Defensive bound on the opponent-reply loop. Play strictly alternates, so one
#: iteration is the normal case; the bound turns any future non-alternating
#: rule into a loud failure instead of a hung request.
MAX_REPLY_PLIES = 8


class SessionError(RuntimeError):
    """Raised for a request that is wrong about the game, not about the rules."""


class GameSession:
    def __init__(
        self,
        *,
        game_id: str,
        red_setup,
        blue_setup,
        human_player: int,
        policy,
        who: dict,
        rules: RulesConfig,
        policy_seed: int,
        folder: GameFolder,
        standard_rules: bool = False,
        practice: bool = False,
        this_computer: bool = True,
        setup_origin: "tuple[dict, dict] | None" = None,
        setup_provenance: "dict | None" = None,
    ) -> None:
        self.game_id = game_id
        self.human_player = human_player
        self.policy = policy
        self.who = who
        self.setups = ([int(p) for p in red_setup], [int(p) for p in blue_setup])
        #: Where each army came from. Goes into the saved game, never to the browser.
        self.setup_origin = setup_origin or ({}, {})
        #: What the browser may know about the same thing.
        self.setup_provenance = setup_provenance or {}
        self.standard_rules = standard_rules
        self.practice = practice
        self.this_computer = this_computer
        self.state = create_game(
            red_setup, blue_setup, rules=rules_with_hint(rules, FIXED), game_id=game_id
        )
        self.opponent = OpponentSeat(
            policy,
            game_id=game_id,
            red_setup=red_setup,
            blue_setup=blue_setup,
            rules=rules,
            policy_seed=policy_seed,
        )
        self.started = now()
        self.takebacks = 0
        self.your_seconds: "list[float]" = []
        self.ai_seconds: "list[float]" = []
        #: What the recorder said, once the game has ended, and for which moves.
        self.saved: "dict | None" = None
        self._saved_moves: "list[int]" = []
        self._folder = folder
        self._undo: list = []
        self._turn_began = time.monotonic()
        self._lock = threading.RLock()

    # -- identity ----------------------------------------------------------

    @property
    def opponent_player(self) -> int:
        return opponent_of(self.human_player)

    def opponent_describe(self) -> dict:
        return {
            "policy_id": self.policy.policy_id,
            "policy_version": self.policy.policy_version,
            "name": self.who["name"],
            "description": self.policy.description,
            "plays": PLAYER_NAMES[self.opponent_player],
        }

    # -- saving ------------------------------------------------------------

    def save_if_finished(self) -> None:
        """Hand a finished game to the recorder. Tries again if that failed before."""
        with self._lock:
            if not self.state.terminal or self.state.total_moves == 0:
                return
            if self.saved is not None and self.saved["saved"]:
                return
            try:
                self.saved = self._folder.save(self)
                self._saved_moves = list(self.state.action_history)
            except SaveError as error:
                self.saved = {"saved": False, "problem": str(error)}

    def recording(self) -> dict:
        """What the screen says about saving: will it count, and did it save."""
        with self._lock:
            reasons = reasons_not_to_count(
                kind=self.who["kind"],
                standard_rules=self.standard_rules,
                takebacks=self.takebacks,
                practice=self.practice,
                this_computer=self.this_computer,
            )
            already = bool(self.saved and self.saved["saved"])
            return {
                "counts": not reasons and not already,
                "why_not": reasons,
                "series": self.who["series"],
                "games_to_play": self.who["games_to_play"],
                "score": self._folder.score_of(self.who["fingerprint"]),
                "total": self._folder.total(),
                "saved": self.saved if self.state.terminal else None,
                # False when a move was taken back after the end and this is a new ending.
                "this_ending": self._saved_moves == self.state.action_history,
                # Play that goes on after the first ending isn't saved again.
                "already_saved": already and not self.state.terminal,
            }

    # -- takeback ----------------------------------------------------------

    def can_undo(self) -> bool:
        return bool(self._undo)

    def _push_undo(self) -> None:
        self._undo.append(create_snapshot(self.state, include_history=True))
        if len(self._undo) > UNDO_DEPTH:
            self._undo.pop(0)

    def undo(self) -> None:
        """Rewind to just before the human's last move."""
        with self._lock:
            if not self._undo:
                raise SessionError("there is nothing to take back")
            self.state = restore_snapshot(self._undo.pop())
            self.takebacks += 1
            if self.saved is not None and not self.saved["saved"]:
                self.saved = None
            self._forget_times()
            self._turn_began = time.monotonic()

    def _forget_times(self) -> None:
        """Drop the thinking times of moves that are no longer on the board."""
        by_side = {RED: (self.state.total_moves + 1) // 2, BLUE: self.state.total_moves // 2}
        del self.your_seconds[by_side[self.human_player]:]
        del self.ai_seconds[by_side[self.opponent_player]:]

    # -- play --------------------------------------------------------------

    def play_opponent_replies(self) -> None:
        """Let the opponent move for as long as it is their turn."""
        with self._lock:
            for _ in range(MAX_REPLY_PLIES):
                if self.state.terminal or self.state.acting_player != self.opponent_player:
                    self._turn_began = time.monotonic()
                    return
                action, legal, seconds = self.opponent.choose(self.state)
                apply_action(self.state, action, legal)
                self.ai_seconds.append(round(seconds, 3))
            raise SessionError(
                f"the opponent kept the turn for {MAX_REPLY_PLIES} plies; play should alternate"
            )

    def human_move(self, source: int, destination: int) -> None:
        """Apply the human's move, then the opponent's reply.

        Legality is not pre-checked here on purpose. `apply_action` is the
        legality authority and raises `IllegalActionError` naming the action,
        leaving the state completely unchanged; duplicating the check would
        create a second, drift-prone opinion about what is legal.
        """
        with self._lock:
            if self.state.terminal:
                raise TerminalStateError(
                    f"this game is already over ({self.state.terminal_reason})"
                )
            if self.state.acting_player != self.human_player:
                raise SessionError("it is not your turn")

            thought = time.monotonic() - self._turn_began
            self._push_undo()
            try:
                apply_action(self.state, encode_action(source, destination))
            except (IllegalActionError, ValueError):
                # Nothing was applied, so the snapshot must not linger as a
                # takeback for a move that never happened.
                self._undo.pop()
                raise
            self.your_seconds.append(round(thought, 2))
            try:
                self.play_opponent_replies()
            except Exception as error:
                # Without an answer the game would be stuck on the AI's turn.
                # Put the board back so the same move can be tried again.
                self.state = restore_snapshot(self._undo.pop())
                self._forget_times()
                raise SessionError(
                    f"The AI couldn't answer, so your move was put back. Try it again. ({error})"
                ) from error
            self.save_if_finished()


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class SessionStore:
    """In-memory session table with a hard capacity, oldest evicted first."""

    def __init__(self, folder: "GameFolder | None" = None, capacity: int = 64) -> None:
        self.folder = folder if folder is not None else GameFolder()
        self._sessions: "dict[str, GameSession]" = {}
        self._capacity = capacity
        self._lock = threading.Lock()
        self._seed_counter = itertools.count(1)

    def create(
        self,
        *,
        human_setup,
        opponent_setup,
        human_player: int,
        policy,
        who: dict,
        rules: RulesConfig,
        policy_seed: "int | None" = None,
        human_origin: "dict | None" = None,
        opponent_origin: "dict | None" = None,
        **conditions,
    ) -> GameSession:
        human_is_red = human_player == RED
        origins = (human_origin or {}, opponent_origin or {})
        session = GameSession(
            game_id=uuid.uuid4().hex[:12],
            red_setup=human_setup if human_is_red else opponent_setup,
            blue_setup=opponent_setup if human_is_red else human_setup,
            human_player=human_player,
            policy=policy,
            who=who,
            rules=rules,
            policy_seed=(
                policy_seed if policy_seed is not None else next(self._seed_counter) * 7919
            ),
            folder=self.folder,
            setup_origin=origins if human_is_red else origins[::-1],
            **conditions,
        )
        self.save_leftovers()
        # The opponent may hold the first move (a blue human against red's
        # opening), and `create_game` can even hand back an already-terminal
        # position when the mobility rule strands the first player at ply 0.
        session.play_opponent_replies()

        with self._lock:
            while len(self._sessions) >= self._capacity:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[session.game_id] = session
        return session

    def save_leftovers(self) -> int:
        """Try again to save finished games that couldn't be saved at the time.

        Called whenever the setup page looks for new versions, when a new game
        starts, and on the way out, so nobody has to remember to press a button.
        Returns how many still aren't saved.
        """
        left = 0
        for session in list(self._sessions.values()):
            if session.saved is not None and not session.saved["saved"]:
                session.save_if_finished()
                left += not session.saved["saved"]
        return left

    def get(self, game_id: str) -> GameSession:
        session = self._sessions.get(game_id)
        if session is None:
            raise SessionError(f"unknown game {game_id!r}; it may have expired")
        return session

    def drop(self, game_id: str) -> None:
        """Forget a game, unless it is finished and still waiting to be saved."""
        self.save_leftovers()
        with self._lock:
            session = self._sessions.get(game_id)
            if session is not None and not (session.saved and not session.saved["saved"]):
                del self._sessions[game_id]
