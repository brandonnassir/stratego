"""The bomb fix, switched on separately for each AI.

The bug
-------
When a piece stands next to an enemy and doesn't attack, the engine writes down
"could have attacked, but didn't", and the AI gets to read that note. Bombs and
flags can't attack, so the engine never wrote the note for them. A hidden piece
with no note therefore had to be a bomb or the flag, and the AI learned that.

The fix
-------
Every piece that stood next to an enemy and didn't attack gets the note, bombs
and flags included. That is all a player looking at a real board could write
down, so the note no longer says anything about what the piece is.

Why it isn't simply switched on
-------------------------------
Models trained before the fix lean on the missing notes. In the December 2026
tests, giving them fixed notes dropped the current version from 85% to 67%
against the toughest bot. So each AI reads the notes it was trained with:
`"old"` for everything up to Phase 18, `"fixed"` for models trained after.

The choice travels on the game's rules object, because the engine already hands
that same object to every copy it makes of a position, including the ones the
look-ahead plays forward. The rules of play themselves are identical either way.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from stratego.engine import behavior
from stratego.engine.constants import RulesConfig
from stratego.engine.coordinates import NEIGHBOURS
from stratego.engine.legal_moves import adjacent_attack_opportunities as _old_notes
from stratego.engine.state import GameState

#: Bombs and flags never get the note (the bug). What models up to Phase 18 read.
OLD = "old"
#: Every piece gets the note. What models trained after the fix read.
FIXED = "fixed"
HINTS = (OLD, FIXED)


@dataclass(frozen=True)
class FixedNotesRules(RulesConfig):
    """The same rules of play, with the fixed notes switched on."""


def rules_with_hint(rules: RulesConfig, hint: str) -> RulesConfig:
    """The same rules of play, writing the notes one kind of AI was trained with."""
    if hint not in HINTS:
        raise ValueError(f"unknown bomb hint {hint!r}; expected one of {HINTS}")
    values = {field.name: getattr(rules, field.name) for field in fields(RulesConfig)}
    return FixedNotesRules(**values) if hint == FIXED else RulesConfig(**values)


def hint_of(state: GameState) -> str:
    return FIXED if isinstance(state.rules, FixedNotesRules) else OLD


def _fixed_notes(state: GameState, player: int) -> "dict[int, list[int]]":
    """Every living piece of `player` standing next to an enemy, and which enemies.

    The engine's own function without its "can this piece move at all?" test.
    Nothing here looks at a piece's type.
    """
    board = state.board
    pieces = state.pieces
    noted: "dict[int, list[int]]" = {}
    for record in state.pieces_of(player):
        if not record.alive:
            continue
        targets = [
            board[square]
            for square in NEIGHBOURS[record.current_square]
            if board[square] is not None and pieces[board[square]].owner != player
        ]
        if targets:
            noted[record.piece_id] = targets
    return noted


def _notes_for_this_game(state: GameState, player: int) -> "dict[int, list[int]]":
    if isinstance(state.rules, FixedNotesRules):
        return _fixed_notes(state, player)
    return _old_notes(state, player)


# The engine looks this name up each time it plays a move, so replacing it here
# covers real moves and look-ahead moves alike.
behavior.adjacent_attack_opportunities = _notes_for_this_game
