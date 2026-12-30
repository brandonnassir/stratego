"""Puts the trained models in place on a computer that got this game from GitHub.

    python3 get_models.py                 looks in the project next to this folder
    python3 get_models.py /Volumes/X ...  also looks in these places

The models aren't on GitHub, so each computer uses the copies it already has.
Every file is checked against a fingerprint, so both computers are certain to
play with the same models. Nothing is moved or changed, only copied here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"

#: Where it goes, the names it goes by elsewhere, and its fingerprint (SHA-256).
NEEDED = {
    "current_version/p24_source_readonly.pt": (
        ("p24_source_readonly.pt", "hour_024.pt"),
        "9bf256a9b085176bf48c1eca424fa10cef109f09c90999b23be62e685e917fb1",
    ),
    "current_version/b24_belief_v1.pt": (
        ("b24_belief_v1.pt",),
        "b030b7184c3ce7265fb51eaef2a5add4f4eab05b355b8af60e2dc083770d2b14",
    ),
}

#: Earlier versions. The game leaves out any that are missing.
OPTIONAL = {
    "selfplay_c1_v1.pt": (
        ("selfplay_c1_v1.pt", "phase9_anchor_readonly.pt"),
        "dfd698e5b6cf536a523bdd35dd3a32a513c2d83fb7c3936524d59786179b10ea",
    ),
    "training_weights/hour_006.pt": (
        ("hour_006.pt",), "d0d55e86dc08a4d0dc81b17d9c387a0e6feb2a7b1ed63d9f0ee4f137269f6c8f",
    ),
    "training_weights/hour_012.pt": (
        ("hour_012.pt",), "85952e4bac01b6a88885eab0ef5671d42a9c0e73fa722fc9bafb5bc531542844",
    ),
    "training_weights/hour_018.pt": (
        ("hour_018.pt",), "aa2cc39b3867264e939c5361b32f5d10b8a3e5e268e2d99635f8d9bc00ec2412",
    ),
    "training_weights/hour_024.pt": (
        ("hour_024.pt", "p24_source_readonly.pt"),
        "9bf256a9b085176bf48c1eca424fa10cef109f09c90999b23be62e685e917fb1",
    ),
}

#: Looked in when they exist. The last one is the project's external drive.
USUAL_PLACES = (
    HERE.parent / "search_items_test",
    HERE.parent / "checkpoints",
    Path("/Volumes/Brandon_Washington/stratego_phase14/evaluations/weights"),
)


def fingerprint(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as opened:
        for block in iter(lambda: opened.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_files(places, names: "set[str]") -> "dict[str, list[Path]]":
    """Every file with one of these names, following links but never in circles."""
    found: "dict[str, list[Path]]" = {name: [] for name in names}
    seen = set()
    for place in places:
        for folder, inside, files in os.walk(place, followlinks=True):
            real = os.path.realpath(folder)
            if real in seen:
                inside.clear()
                continue
            seen.add(real)
            for name in names.intersection(files):
                found[name].append(Path(folder) / name)
    return found


def get_models(places, models: Path = MODELS) -> "dict[str, str]":
    """Copy what's missing. Returns what happened to each file."""
    wanted = {**NEEDED, **OPTIONAL}
    found = None
    outcome = {}
    for goes_to, (names, expected) in wanted.items():
        target = models / goes_to
        if target.is_file() and fingerprint(target) == expected:
            outcome[goes_to] = "already here"
            continue
        if found is None:
            found = find_files(places, {name for names, _ in wanted.values() for name in names})
        same = next(
            (file for name in names for file in found[name] if fingerprint(file) == expected), None
        )
        if same is None:
            other = any(found[name] for name in names)
            outcome[goes_to] = "only found a different file with that name" if other else "not found"
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = target.with_name(f".{target.name}.copying")
        shutil.copyfile(same, draft)
        os.replace(draft, target)
        outcome[goes_to] = f"copied from {same}"
    return outcome


def main() -> int:
    places = [Path(place).expanduser() for place in sys.argv[1:]]
    outcome = get_models([*places, *(place for place in USUAL_PLACES if place.is_dir())])
    for goes_to, happened in outcome.items():
        print(f"  {goes_to:<42} {happened}")
    if all(outcome[name] == "already here" or outcome[name].startswith("copied") for name in NEEDED):
        print("\nThe current version is ready to play. Start the game with ./run.sh")
        return 0
    print("\nThe current version's models are missing. Say where they are:")
    print("  python3 get_models.py /path/to/a/folder/that/has/them")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
