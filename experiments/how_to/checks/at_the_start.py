#!/usr/bin/env python3
"""Reminds a new session where the rules and the record are.

Claude Code calls this when a session starts (a SessionStart check). Whatever it prints is
given to the agent before the first message. It never stops anything.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # leave no __pycache__ folder behind in the project
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_records import all_records, ended, read_record, short  # noqa: E402


def main():
    lines = [
        "Stratego project. Before anything else, read CLAUDE.md in the folder above this repository (Dev/Github/stratego).",
        "The written record is the tracker page. Its link and the rules for updating it are in CLAUDE.md.",
        "Nothing gets built, trained or changed until Brandon says go. Every run needs a written record first: experiments/how_to/start_a_run.md.",
    ]
    try:
        running, unfinished = [], []
        for run_md in all_records():
            fields = read_record(run_md) or {}
            if not ended(fields):
                running.append("%s (started %s)" % (short(run_md.parent), fields.get("Started") or "at an unknown time"))
            elif not fields.get("Page updated"):
                unfinished.append(short(run_md.parent))
        if running:
            lines.append("Runs still marked as running. Check whether each one has ended, and record it:")
            lines += ["- " + r for r in running]
        if unfinished:
            lines.append("Runs that ended but aren't on the tracker page yet:")
            lines += ["- " + r for r in unfinished]
    except Exception as error:
        lines.append("(The list of open runs could not be read: %s)" % error)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
