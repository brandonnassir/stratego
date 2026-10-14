"""The 1,000 baseline boards every Phase 19 comparison is played on.

The 1,000 setups are all 800 of the setup library's test split plus 200 drawn
from its validation split; no Phase 8 or Phase 9 model ever trained on them.
Board `k` pairs two of these setups, one per army, so each setup is the red
army on exactly one board and the blue army on exactly one other board.

Every board reaches the engine through the Phase 15 orientation helper, which
re-checks the orientation independently before a game can start.
"""

import hashlib
import random
from dataclasses import dataclass

from ...belief.phase15.orientation import oriented_for
from ...engine.constants import BLUE, RED
from ...setups.library import read_library_jsonl

LIBRARY_PATH = "data/setups/setup_library_v1.jsonl"
BOARD_COUNT = 1000
VALIDATION_SETUPS = 200
#: Seeds for the validation draw and the pairing. Changing either makes a
#: different board set, which must then get a new name.
SETUP_DRAW_SEED = "phase19 baseline boards v1: validation draw"
PAIRING_SEED = "phase19 baseline boards v1: pairing"


@dataclass(frozen=True)
class Board:
    index: int
    red_setup_id: str
    blue_setup_id: str
    red_canonical: tuple
    blue_canonical: tuple

    def engine_setups(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """`(red army, blue army)` in engine order, orientation-checked."""
        return oriented_for(self.red_canonical, RED), oriented_for(self.blue_canonical, BLUE)


def baseline_boards(library_path: str = LIBRARY_PATH) -> list[Board]:
    entries = sorted(read_library_jsonl(library_path), key=lambda entry: entry.base_setup_id)
    test = [entry for entry in entries if entry.split == "test"]
    validation = [entry for entry in entries if entry.split == "validation"]
    drawn = random.Random(SETUP_DRAW_SEED).sample(validation, VALIDATION_SETUPS)
    setups = test + sorted(drawn, key=lambda entry: entry.base_setup_id)
    if len(setups) != BOARD_COUNT:
        raise ValueError(f"expected {BOARD_COUNT} setups, found {len(setups)}")

    # Shuffle once, then pair each setup with the next one round the circle:
    # every setup is red once and blue once, and never faces itself.
    order = list(range(BOARD_COUNT))
    random.Random(PAIRING_SEED).shuffle(order)
    boards = []
    for index in range(BOARD_COUNT):
        red = setups[order[index]]
        blue = setups[order[(index + 1) % BOARD_COUNT]]
        boards.append(
            Board(
                index=index,
                red_setup_id=red.base_setup_id,
                blue_setup_id=blue.base_setup_id,
                red_canonical=tuple(red.canonical_setup),
                blue_canonical=tuple(blue.canonical_setup),
            )
        )
    return boards


def boards_digest(boards: "list[Board]") -> str:
    """Identity of a board set: SHA-256 over `index red_id blue_id` lines."""
    lines = "\n".join(f"{b.index} {b.red_setup_id} {b.blue_setup_id}" for b in boards)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()
