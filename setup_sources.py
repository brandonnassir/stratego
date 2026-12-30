"""The ways a starting arrangement can be produced.

The library, the evaluation bank and uniform random already exist in the
project. Two more wall the flag in with bombs, for AI versions that ask for it,
and a version can also bring a file of its own arrangements. This module picks
one, hands it the seed, and returns the result in the two shapes the client needs:

- ``setup``: the engine-ready 40-tuple in the player's own `SETUP_SQUARES`
  order, which is what `create_game` consumes;
- ``placements``: the ``{square: piece_type}`` map, which is what a board
  editor draws.

Nothing here decides legality. `validate_setup_placement` is the authority for
a hand-built arrangement, and the sampler's own acceptance stack is the
authority for a library draw.
"""

import json
import random
from pathlib import Path

from stratego.engine.constants import (
    BOARD_COLUMNS,
    BOMB,
    FLAG,
    PIECE_COUNTS,
    PIECES_PER_PLAYER,
    PLAYER_BY_NAME,
)
from stratego.engine.setup import (
    SetupError,
    random_setup,
    setup_to_placements,
    validate_setup,
    validate_setup_placement,
)
from stratego.evaluation.setup_bank import DEFAULT_BANK_ROOT_SEED, generate_setup_pair
from stratego.setups.contracts import SPLITS
from stratego.setups.identity import canonical_neighbours, orient_setup
from stratego.setups.sampler import DEFAULT_PROFILE, load_library_index, sample_setup

#: Repository root, so the relative library path in `contracts.py` resolves no
#: matter what directory the server was started from. The library itself lives
#: under `data/setups/` (or a nested `gpt_agent/data/setups/` checkout).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
_NESTED_GPT_AGENT = PROJECT_ROOT / "gpt_agent"
GPT_AGENT_ROOT = _NESTED_GPT_AGENT if _NESTED_GPT_AGENT.is_dir() else PROJECT_ROOT

SETUP_SOURCES = ("library", "bank", "random", "walled_in", "random_walled_in")

#: Draws from the library before giving up on finding a walled-in flag. About
#: one draw in seven has one, so this is never reached in practice.
WALLED_IN_TRIES = 1000

_library_index = None


class SetupSourceError(ValueError):
    """Raised when a setup cannot be produced from the requested source."""


def _library_jsonl() -> Path:
    candidates = (
        PROJECT_ROOT / "data" / "setups" / "setup_library_v1.jsonl",
        GPT_AGENT_ROOT / "data" / "setups" / "setup_library_v1.jsonl",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise SetupSourceError(
        "the setup library is not present at "
        + " or ".join(str(path) for path in candidates)
        + "; choose the evaluation bank or uniform random instead"
    )


def _library() -> object:
    """Load and cache the Phase 7 base library index (about 8,000 entries)."""
    global _library_index
    if _library_index is None:
        _library_index = load_library_index(str(_library_jsonl()))
    return _library_index


def library_available() -> bool:
    try:
        _library()
    except Exception:
        return False
    return True


def _from_library(player: int, seed: int, split: str) -> tuple[tuple[int, ...], dict]:
    if split not in SPLITS:
        raise SetupSourceError(f"unknown library split {split!r}; expected one of {SPLITS}")
    sampled = sample_setup(split, seed, DEFAULT_PROFILE, index=_library())
    provenance = {
        "source": "library",
        "split": split,
        "seed": seed,
        "profile": DEFAULT_PROFILE.name,
        "family_id": sampled.family_id,
        "base_setup_id": sampled.base_setup_id,
        "reflection_applied": sampled.reflection_applied,
        "perturbation_applied": sampled.perturbation_applied,
        "label": f"{sampled.family_id} / {sampled.base_setup_id}",
    }
    return sampled.oriented(player), provenance


def _from_bank(player: int, seed: int) -> tuple[tuple[int, ...], dict]:
    pair_id = abs(int(seed)) % 100_000
    pair = generate_setup_pair(pair_id, root_seed=DEFAULT_BANK_ROOT_SEED)
    provenance = {
        "source": "bank",
        "seed": seed,
        "setup_pair_id": pair.setup_pair_id,
        "bank_version": pair.bank_version,
        "generation_family": pair.generation_family,
        "label": f"bank pair #{pair.setup_pair_id}",
    }
    return pair.setup_for(player), provenance


def _from_random(player: int, seed: int) -> tuple[tuple[int, ...], dict]:
    setup = random_setup(random.Random(seed), player)
    return setup, {"source": "random", "seed": seed, "label": f"uniform seed {seed}"}


def flag_is_walled_in(canonical) -> bool:
    """True when a bomb stands on every open side of the flag."""
    flag = list(canonical).index(FLAG)
    return all(canonical[cell] == BOMB for cell in canonical_neighbours(flag))


def _from_library_walled_in(player: int, seed: int, split: str) -> tuple[tuple[int, ...], dict]:
    """A library arrangement whose flag is walled in, drawn until one turns up."""
    draws = random.Random(seed)
    for _ in range(WALLED_IN_TRIES):
        sampled = sample_setup(split, draws.randrange(1, 2**31), DEFAULT_PROFILE, index=_library())
        if flag_is_walled_in(sampled.canonical):
            return sampled.oriented(player), {
                "source": "walled_in",
                "split": split,
                "seed": seed,
                "family_id": sampled.family_id,
                "base_setup_id": sampled.base_setup_id,
                "label": f"{sampled.family_id} / {sampled.base_setup_id}, flag walled in",
            }
    raise SetupSourceError("the library gave no arrangement with a walled-in flag")


def _from_random_walled_in(player: int, seed: int) -> tuple[tuple[int, ...], dict]:
    """Flag on the back row with bombs on every open side, everything else random."""
    draws = random.Random(seed)
    flag = draws.randrange(BOARD_COLUMNS)
    placed = {flag: FLAG}
    placed.update({cell: BOMB for cell in canonical_neighbours(flag)})
    rest = [piece for piece, count in PIECE_COUNTS.items() for _ in range(count)]
    for piece in placed.values():
        rest.remove(piece)
    draws.shuffle(rest)
    canonical = tuple(
        placed[cell] if cell in placed else rest.pop() for cell in range(PIECES_PER_PLAYER)
    )
    return orient_setup(canonical, player), {
        "source": "random_walled_in",
        "seed": seed,
        "label": f"random with a walled-in flag, seed {seed}",
    }


def read_boards_file(path: Path) -> list[tuple[int, ...]]:
    """The arrangements in a version's own file: lists of 40 pieces, back row first."""
    try:
        entries = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SetupSourceError(f"{Path(path).name} can't be read: {error}") from error
    if isinstance(entries, dict):
        entries = entries.get("setups")
    if not isinstance(entries, list) or not entries:
        raise SetupSourceError(f"{Path(path).name} has no list of arrangements in it")
    boards = []
    for number, entry in enumerate(entries, start=1):
        try:
            boards.append(validate_setup(tuple(int(piece) for piece in entry), 0))
        except (TypeError, ValueError) as error:
            raise SetupSourceError(
                f"arrangement {number} in {Path(path).name} isn't legal: {error}"
            ) from error
    return boards


def setup_from_boards(boards: list, player: int, seed: int) -> dict:
    """One arrangement from a version's own list, in the shape `generate_setup` returns."""
    index = random.Random(seed).randrange(len(boards))
    setup = orient_setup(boards[index], player)
    return _packed(setup, player, {
        "source": "own_boards",
        "seed": seed,
        "label": f"its own arrangement {index + 1} of {len(boards)}",
    })


def generate_setup(
    source: str, player: int, seed: int, split: str = "train"
) -> dict:
    """Produce one setup for `player` from the named source.

    Returns the engine-ready tuple, the editor-ready placement map and the
    provenance needed to reproduce the same arrangement.
    """
    if source == "library":
        setup, provenance = _from_library(player, seed, split)
    elif source == "bank":
        setup, provenance = _from_bank(player, seed)
    elif source == "random":
        setup, provenance = _from_random(player, seed)
    elif source == "walled_in":
        setup, provenance = _from_library_walled_in(player, seed, split)
    elif source == "random_walled_in":
        setup, provenance = _from_random_walled_in(player, seed)
    else:
        raise SetupSourceError(
            f"unknown setup source {source!r}; expected one of {SETUP_SOURCES}"
        )
    return _packed(setup, player, provenance)


def _packed(setup, player: int, provenance: dict) -> dict:
    setup = validate_setup(setup, player)
    return {
        "player": player,
        "setup": list(setup),
        "placements": {
            str(square): piece_type
            for square, piece_type in setup_to_placements(setup, player).items()
        },
        "provenance": provenance,
    }


def setup_from_placements(placements: dict, player: int) -> tuple[int, ...]:
    """Convert an editor's ``{square: piece_type}`` map into a validated setup.

    Square keys arrive from JSON as strings. `validate_setup_placement` raises
    `SetupError` naming the specific violated condition, which the HTTP layer
    forwards verbatim so the user sees the engine's own wording.
    """
    try:
        decoded = {int(square): int(piece_type) for square, piece_type in placements.items()}
    except (TypeError, ValueError) as error:
        raise SetupError(f"malformed placement map: {error}") from error
    return validate_setup_placement(decoded, player)


def player_from_name(name: str) -> int:
    try:
        return PLAYER_BY_NAME[str(name).lower()]
    except KeyError:
        raise SetupSourceError(f"unknown player {name!r}; expected 'red' or 'blue'") from None
