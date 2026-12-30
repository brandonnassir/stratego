"""The Stratego game you play in the browser.

This package adds no rules of its own. What is legal, what happened and what a
player may see are all answered by the engine in `engine/stratego`.

The browser is treated as a player who must not see hidden pieces, so the
server only sends what the engine says that player may know:

- :func:`stratego.engine.events.public_board_view` for the position,
- :func:`stratego.engine.events.filter_events_for_observer` for the log,
- :func:`stratego.engine.legal_moves.legal_actions` for move targets, and only
  while the human is the acting player.

No hidden piece type leaves the server before the game is over.
"""

import sys
from pathlib import Path

WEBAPP_VERSION = "stratego_webapp_v2"

#: The game carries its own copy of the rules and model code, so nothing it
#: needs changes when another folder on this computer does. `engine/SOURCE.md`
#: says exactly which version it is.
ENGINE_ROOT = Path(__file__).resolve().parent / "engine"


def _use_own_engine() -> None:
    """Make `import stratego` mean the copy in `engine/`, whatever else is around."""
    loaded = sys.modules.get("stratego")
    if loaded is not None:
        found = Path(getattr(loaded, "__file__", "") or "").resolve()
        if ENGINE_ROOT not in found.parents:
            raise ImportError(
                f"another copy of the engine is already loaded ({found}); start the "
                "game with ./run.sh so it uses its own"
            )
        return
    entry = str(ENGINE_ROOT)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)


_use_own_engine()
