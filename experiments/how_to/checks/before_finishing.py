#!/usr/bin/env python3
"""Sends a session back if a run isn't written down properly.

Claude Code calls this when a session is about to finish its turn (a Stop check).
It reads every run record and complains about:
  - a record with What or Why empty
  - a record with no Page entry (the run isn't on the tracker page's timeline)
  - a run that has finished, failed or stopped, with nothing after "Page updated:"
A run still marked "running" is fine. So is "could not, because <reason>": that is an honest record,
and the morning check will list it.

Exit 0 lets the session finish. Exit 2 sends it back with the text on stderr.
Claude Code stops sending a session back after eight times in a row, so this is a strong nudge, not a lock.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # leave no __pycache__ folder behind in the project
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_records import all_records, ended, read_record, short  # noqa: E402


def problems():
    found = []
    for run_md in all_records():
        fields = read_record(run_md)
        if fields is None:
            continue
        name = short(run_md)
        empty = [f for f in ("What", "Why") if not fields[f]]
        if empty:
            found.append("%s: %s is empty." % (name, " and ".join(empty)))
        if not fields["Page entry"]:
            found.append("%s: the run isn't on the tracker page's timeline yet. Add the entry and put its id after \"Page entry:\"." % name)
        if ended(fields) and not fields["Page updated"]:
            found.append("%s: the run has ended, but its result isn't on the tracker page. Finish its timeline entry, then write yes after \"Page updated:\"." % name)
        if not ended(fields) and not fields["Status"]:
            found.append("%s: Status is empty. Write running, finished, failed or stopped." % name)
    return found


def main():
    try:
        json.load(sys.stdin)
    except Exception:
        pass
    try:
        found = problems()
    except Exception as error:  # never trap a session because this check broke
        sys.stderr.write("The end-of-work check could not run (%s).\n" % error)
        return 0
    if not found:
        return 0
    sys.stderr.write("Before you finish, fix these run records. Brandon wants every run written down.\n\n- "
                     + "\n- ".join(found)
                     + "\n\nIf the tracker page can't be reached, write: could not, because <reason>\n"
                       "The how-to pages: experiments/how_to/start_a_run.md and finish_a_step_or_test.md\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
