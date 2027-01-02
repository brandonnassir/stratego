#!/usr/bin/env python3
"""Start a run from its written record, or refuse if the record isn't filled in.

    .venv/bin/python scripts/start_run.py experiments/phase19/<step or test>/runs/<date>_<name>

It reads run.md in that folder. If What, Why, Command or Page entry is empty, nothing starts.
Otherwise it runs exactly the line after "Command:", from the repository's top folder, and
fills in Started, Status and Finished. "How it went" and "Page updated" are left to whoever
started the run.

The check inside Claude Code (experiments/how_to/checks/before_a_run.py) only sees commands
typed in Claude Code. This works anywhere, and the record can't name a different command from
the one that ran. How to write a record: experiments/how_to/start_a_run.md
"""
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[1] / "experiments" / "how_to" / "checks"
sys.path.insert(0, str(CHECKS))
from run_records import REPO, read_record, short  # noqa: E402

NEEDED = ("What", "Why", "Command", "Page entry")


def why_refused(run_md: Path) -> "str | None":
    """What is wrong with the record, or None if the run may start."""
    fields = read_record(run_md)
    if fields is None:
        return f"there is no record at {short(run_md)}"
    empty = [name for name in NEEDED if not fields[name]]
    if empty:
        return f"{short(run_md)} is missing: {', '.join(empty)}"
    if fields["Started"]:
        return f"{short(run_md)} was already started ({fields['Started']}). A new run needs its own record"
    if Path(__file__).name in fields["Command"]:
        return "Command has to be the run itself, not this launcher"
    return None


def fill_in(run_md: Path, **values: str) -> None:
    """Write values after the first line that starts with each name."""
    text = run_md.read_text(encoding="utf-8")
    for name, value in values.items():
        text = re.sub(rf"(?m)^{name}:.*$", lambda _line: f"{name}: {value}", text, count=1)
    run_md.write_text(text, encoding="utf-8")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def main(arguments: "list[str]") -> int:
    if len(arguments) != 1 or arguments[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if arguments[:1] in (["-h"], ["--help"]) else 2
    folder = Path(arguments[0])
    run_md = (folder if folder.is_absolute() else REPO / folder) / "run.md"
    problem = why_refused(run_md)
    if problem:
        sys.stderr.write(f"Not started: {problem}.\nHow to write a record: experiments/how_to/start_a_run.md\n")
        return 2

    command = read_record(run_md)["Command"].strip("`")
    fill_in(run_md, Started=now(), Status="running")
    print(f"Starting: {command}", flush=True)
    status, code = "stopped", 130
    try:
        code = subprocess.run(
            command, shell=True, cwd=REPO, env=dict(os.environ, RUN_RECORD=short(run_md.parent))
        ).returncode
        status = "finished" if code == 0 else "failed"
    except KeyboardInterrupt:
        pass
    finally:
        fill_in(run_md, Status=status, Finished=now())
    print(f'The run {status}. Now fill in "How it went" in {short(run_md)}, and finish its entry on the tracker page.')
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
