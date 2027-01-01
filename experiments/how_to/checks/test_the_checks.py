#!/usr/bin/env python3
"""Tries the three checks on made-up cases and says whether each behaved as expected.

    python3 experiments/how_to/checks/test_the_checks.py

It works in a temporary folder and changes nothing in the project.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOOD = """# Boards A, first run

What: Train a beginner on library boards.
Why: Step 2 compares five kinds of boards.
Command: .venv/bin/python scripts/phase19_train_basics.py --boards A
Big files go to: /Volumes/Brandon_Washington/stratego_phase19/2_new_basics/boards_a_run_1
Started: 2027-01-02 21:40
Page entry: log/2027-01-02-1-boards-a-run-1
Status: running
Finished:
How it went:
Page updated:
"""


def run(script, event, repo):
    env = dict(os.environ, STRATEGO_REPO_FOR_TESTS=str(repo))
    done = subprocess.run([sys.executable, str(HERE / script)], input=json.dumps(event), text=True, capture_output=True, env=env)
    return done.returncode, done.stdout, done.stderr


def main():
    results = []

    def expect(name, got, want):
        results.append((name, got == want))
        print(("ok      " if got == want else "WRONG   ") + name + ("" if got == want else "  (got %r, wanted %r)" % (got, want)))

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        runs = repo / "experiments/phase19/2_new_basics/runs"
        good = runs / "2027-01-02_boards_a_run_1"; good.mkdir(parents=True); (good / "run.md").write_text(GOOD)
        bare = runs / "2027-01-03_no_record"; bare.mkdir()
        thin = runs / "2027-01-03_thin"; thin.mkdir(); (thin / "run.md").write_text(GOOD.replace("Why: Step 2 compares five kinds of boards.", "Why:"))
        rec = "experiments/phase19/2_new_basics/runs/2027-01-02_boards_a_run_1"

        def bash(command):
            return run("before_a_run.py", {"tool_name": "Bash", "tool_input": {"command": command}}, repo)[0]

        print("Before a run")
        expect("a run with no record is stopped", bash(".venv/bin/python scripts/phase19_train_basics.py --boards A"), 2)
        expect("a run started as a module is stopped", bash("nohup .venv/bin/python -m stratego.training.phase19.warm_start &"), 2)
        expect("a run after cd is stopped", bash("cd phase_19_onward && python3 scripts/run_phase20_training.py"), 2)
        expect("a script kept under experiments is stopped", bash("python3 experiments/phase19/2_new_basics/make_games.py"), 2)
        expect("a run behind caffeinate is stopped", bash("caffeinate -i nice -n 10 python scripts/phase19_train_basics.py"), 2)
        expect("a run with its record goes ahead", bash("RUN_RECORD=%s .venv/bin/python scripts/phase19_train_basics.py --boards A" % rec), 0)
        expect("a record with no run.md is stopped", bash("RUN_RECORD=experiments/phase19/2_new_basics/runs/2027-01-03_no_record python scripts/phase19_train_basics.py"), 2)
        expect("a record with an empty Why is stopped", bash("RUN_RECORD=experiments/phase19/2_new_basics/runs/2027-01-03_thin python scripts/phase19_train_basics.py"), 2)
        expect("a quick check goes ahead", bash("RUN_RECORD=quick_check python scripts/phase19_train_basics.py --games 10"), 0)
        expect("the tests go ahead", bash(".venv/bin/python -m pytest tests/evaluation/phase19 -q"), 0)
        expect("asking a script for help goes ahead", bash("python scripts/phase19_two_rules.py --help"), 0)
        expect("reading a script goes ahead", bash("cat scripts/phase19_two_rules.py | head -50"), 0)
        expect("searching for the word python goes ahead", bash("grep -n python scripts/phase19_two_rules.py"), 0)
        expect("an older phase's script goes ahead", bash("python scripts/phase18_g1_control.py"), 0)
        expect("git goes ahead", bash("git status && git log -3"), 0)
        expect("these checks' own test goes ahead", bash("python3 experiments/how_to/checks/test_the_checks.py"), 0)
        expect("a tool that isn't the shell is ignored", run("before_a_run.py", {"tool_name": "Write", "tool_input": {"file_path": "x"}}, repo)[0], 0)
        expect("bad input never blocks", subprocess.run([sys.executable, str(HERE / "before_a_run.py")], input="not json", text=True, capture_output=True).returncode, 0)

        print("Before finishing")
        stop = lambda: run("before_finishing.py", {"hook_event_name": "Stop", "stop_hook_active": False}, repo)
        code, _, err = stop()
        expect("a record with an empty Why sends the session back", code, 2)
        expect("the message names the record", "2027-01-03_thin" in err, True)
        (thin / "run.md").write_text(GOOD)
        expect("a run still running lets the session finish", stop()[0], 0)
        (good / "run.md").write_text(GOOD.replace("Status: running", "Status: finished").replace("Finished:", "Finished: 2027-01-03 08:10"))
        expect("a finished run that isn't on the page sends the session back", stop()[0], 2)
        (good / "run.md").write_text(GOOD.replace("Status: running", "Status: finished").replace("Page updated:", "Page updated: yes"))
        expect("a finished run that is on the page lets it finish", stop()[0], 0)
        (good / "run.md").write_text(GOOD.replace("Page entry: log/2027-01-02-1-boards-a-run-1", "Page entry:"))
        expect("a run with no page entry sends the session back", stop()[0], 2)
        (good / "run.md").write_text(GOOD.replace("Page entry: log/2027-01-02-1-boards-a-run-1", "Page entry: could not, because the page was unreachable"))
        expect("an honest \"could not\" lets it finish", stop()[0], 0)

        print("At the start")
        code, out, _ = run("at_the_start.py", {"hook_event_name": "SessionStart", "source": "startup"}, repo)
        expect("it never stops a session", code, 0)
        expect("it points to CLAUDE.md", "CLAUDE.md" in out, True)
        expect("it lists the run still running", "2027-01-02_boards_a_run_1" in out, True)
        empty = Path(tmp) / "empty"; empty.mkdir()
        expect("it works in a folder with no runs", run("at_the_start.py", {}, empty)[0], 0)
        expect("the end check works with no runs", run("before_finishing.py", {}, empty)[0], 0)

    passed = sum(ok for _, ok in results)
    print("\n%d of %d behaved as expected." % (passed, len(results)))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
