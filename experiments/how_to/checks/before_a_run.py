#!/usr/bin/env python3
"""Stops a run that has no written record.

Claude Code calls this before every shell command (a PreToolUse check on Bash).
A run is a command that starts a Phase 19 or later script or module, or a script
kept under experiments/. To pass, the command must start with
    RUN_RECORD=<the run's folder>
and that folder must hold a run.md with What, Why, Command and Page entry filled in.
    RUN_RECORD=quick_check
is for a quick check that makes nothing worth keeping.

Exit 0 lets the command through. Exit 2 stops it, and the text on stderr goes to the agent.
If this check itself breaks, it lets the command through rather than block by accident.
"""
import json
import re
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # leave no __pycache__ folder behind in the project
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_records import REPO, read_record, short  # noqa: E402

PHASE = r"phase(?:19|[2-9][0-9])"                      # Phase 19 and later
RUN_SCRIPT = re.compile(r"^(?:run_)?%s\w*\.py$" % PHASE)
RUN_MODULE = re.compile(r"^stratego\.(?:[\w.]*\.)?%s(?:\.|$|\w)" % PHASE)
WRAPPERS = {"nohup", "time", "env", "nice", "caffeinate", "exec", "command", "stdbuf", "setsid"}
SHELLS = {"bash", "sh", "zsh"}
NOT_RUNS = {"pytest", "py_compile", "pyflakes", "ruff", "mypy", "pip", "venv", "compileall", "json.tool", "unittest"}
RECORD = re.compile(r"""(?:^|[\s;&|(])RUN_RECORD=(?:"([^"]*)"|'([^']*)'|([^\s;&|)]+))""")
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def simple_commands(command):
    """Split a shell command line at ; && || | & and new lines. Good enough to find what is being started."""
    return [c.strip() for c in re.split(r"\n|;|&&|\|\||\||&", command) if c.strip()]


def under_experiments(path):
    p = path.replace("\\", "/")
    return "experiments/" in p and "experiments/how_to/" not in p


def is_run(simple):
    """True if this one command starts a run."""
    try:
        words = shlex.split(simple, posix=True)
    except ValueError:
        words = simple.split()
    # step over VAR=value, wrappers such as nohup, and the wrappers' own options
    i, in_wrapper = 0, False
    while i < len(words):
        w = words[i]
        if ASSIGN.match(w):
            i += 1
        elif Path(w).name in WRAPPERS:
            in_wrapper = True
            i += 1
        elif in_wrapper and w.startswith("-"):
            i += 1
            if i < len(words) and re.match(r"^\d+$", words[i]):   # an option's number, as in: nice -n 10
                i += 1
        else:
            break
    if i >= len(words):
        return False
    program, rest = Path(words[i]).name, words[i + 1:]
    if any(a in ("--help", "-h") for a in rest):
        return False
    if re.match(r"^python[0-9.]*$", program):
        j = 0
        while j < len(rest):
            a = rest[j]
            if a == "-m":
                module = rest[j + 1] if j + 1 < len(rest) else ""
                return module not in NOT_RUNS and bool(RUN_MODULE.match(module))
            if a == "-c":
                return False
            if a.startswith("-"):
                j += 2 if a in ("-W", "-X") else 1
                continue
            return a.endswith(".py") and (bool(RUN_SCRIPT.match(Path(a).name)) or under_experiments(a))
        return False
    if program in SHELLS:
        for a in rest:
            if a == "-c":
                return False
            if not a.startswith("-"):
                return under_experiments(a)
        return False
    # a script started directly, like ./scripts/phase19_train.py or experiments/.../run.sh
    return bool(RUN_SCRIPT.match(program)) or (under_experiments(words[i]) and program.endswith((".py", ".sh")))


def why_blocked(command):
    """Return None if the command may go ahead, or the text to show the agent."""
    if not any(is_run(c) for c in simple_commands(command)):
        return None
    m = RECORD.search(command)
    value = next((g for g in (m.groups() if m else ()) if g), "")
    how = ("Before a run starts, Brandon wants it written down: what it is and why.\n"
           "1. Make a folder for it: experiments/<phase>/<step or test>/runs/<date>_<name>/\n"
           "2. Copy experiments/how_to/run_record_template.md into it as run.md. Fill in What, Why, Command and Big files go to.\n"
           "3. Add a \"started\" entry to the tracker page's timeline, and put its id after \"Page entry:\".\n"
           "   If the page can't be reached, write: could not, because <reason>\n"
           "4. Start the run again with RUN_RECORD=<that folder> in front of the command.\n\n"
           "If this is only a quick check that makes nothing worth keeping, start it with RUN_RECORD=quick_check.\n"
           "The how-to page: experiments/how_to/start_a_run.md")
    if not value:
        return "This looks like a run, and it has no written record, so it was stopped.\n\n" + how
    if value == "quick_check":
        return None
    folder = Path(value)
    if not folder.is_absolute():
        folder = REPO / value
    fields = read_record(folder / "run.md")
    if fields is None:
        return "RUN_RECORD points to %s, but there is no run.md in it, so the run was stopped.\n\n%s" % (short(folder), how)
    empty = [f for f in ("What", "Why", "Command", "Page entry") if not fields[f]]
    if empty:
        return ("The run's record, %s, is missing: %s. The run was stopped.\n\n%s"
                % (short(folder / "run.md"), ", ".join(empty), how))
    return None


def main():
    try:
        event = json.load(sys.stdin)
        if event.get("tool_name") != "Bash":
            return 0
        reason = why_blocked(str((event.get("tool_input") or {}).get("command") or ""))
    except Exception as error:  # never block because this check broke
        sys.stderr.write("The run check could not run (%s). The command was let through.\n" % error)
        return 0
    if reason:
        sys.stderr.write(reason + "\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
