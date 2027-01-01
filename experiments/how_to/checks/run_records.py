"""Shared by the three checks: where the run records are and how to read one.

A run record is a file named run.md inside
    experiments/<phase>/<step or test>/runs/<date>_<name>/
Its first lines are "Name: value" pairs. See experiments/how_to/run_record_template.md.
Works with Python 3.8 and later, and uses nothing outside the standard library.
"""
import os
import re
from pathlib import Path

# This file is at <repository>/experiments/how_to/checks/run_records.py
REPO = Path(os.environ.get("STRATEGO_REPO_FOR_TESTS") or Path(__file__).resolve().parents[3])
EXPERIMENTS = REPO / "experiments"

FIELDS = ("What", "Why", "Command", "Big files go to", "Started", "Page entry",
          "Status", "Finished", "How it went", "Page updated")
_LINE = re.compile(r"^\s*(%s)\s*:\s*(.*?)\s*$" % "|".join(re.escape(f) for f in FIELDS), re.I)
_CANON = {f.lower(): f for f in FIELDS}


def read_record(run_md):
    """Return the record's fields as a dict, or None if the file can't be read."""
    try:
        text = Path(run_md).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    fields = {f: "" for f in FIELDS}
    seen = set()
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            name = _CANON[m.group(1).lower()]
            if name not in seen:          # the first one counts
                seen.add(name)
                fields[name] = m.group(2)
    return fields


def all_records():
    """Every run.md under experiments/phase*/, sorted."""
    if not EXPERIMENTS.is_dir():
        return []
    return sorted(p for p in EXPERIMENTS.glob("phase*/**/runs/*/run.md") if p.is_file())


def short(path):
    """A path as it is written in the how-to pages: from the repository's top folder."""
    try:
        return str(Path(path).resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(path)


def status_of(fields):
    return (fields.get("Status") or "").strip().lower()


def ended(fields):
    return status_of(fields).startswith(("finished", "failed", "stopped"))
