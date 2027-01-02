"""The launcher refuses a run nobody has written down, and fills in the record of one it starts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "start_run.py"
RUN = "experiments/phase19/2_new_basics/runs/2027-01-02_a_run"
RECORD = """# A run

What: Train a beginner.
Why: Step 2 compares five kinds of boards.
Command: {command}
Big files go to: nowhere
Started:
Page entry: log/2027-01-02-1-a-run
Status: running
Finished:
How it went:
Page updated:
"""


@pytest.fixture
def start(tmp_path):
    folder = tmp_path / RUN
    folder.mkdir(parents=True)

    def start(record):
        if record is not None:
            (folder / "run.md").write_text(record)
        done = subprocess.run(
            [sys.executable, str(LAUNCHER), RUN], capture_output=True, text=True,
            env=dict(os.environ, STRATEGO_REPO_FOR_TESTS=str(tmp_path)),
        )
        after = (folder / "run.md").read_text() if record is not None else ""
        return done, after, tmp_path / "it_ran"

    return start


def record(exit_code=0):
    return RECORD.format(command=f"echo $RUN_RECORD > it_ran; exit {exit_code}")


def test_a_run_with_no_record_is_refused(start):
    done, _after, it_ran = start(None)
    assert done.returncode == 2 and "no record" in done.stderr
    assert not it_ran.exists()


@pytest.mark.parametrize("name", ["What", "Why", "Command", "Page entry"])
def test_a_run_with_part_of_its_record_empty_is_refused(start, name):
    text = "\n".join(f"{name}:" if line.startswith(f"{name}:") else line for line in record().splitlines())
    done, after, it_ran = start(text)
    assert done.returncode == 2 and name in done.stderr
    assert after == text and not it_ran.exists()


def test_a_written_down_run_starts_and_its_record_is_filled_in(start):
    done, after, it_ran = start(record())
    assert done.returncode == 0, done.stderr
    assert it_ran.read_text().strip() == RUN
    lines = dict(line.split(":", 1) for line in after.splitlines() if ":" in line)
    assert lines["Status"].strip() == "finished"
    assert lines["Started"].strip() and lines["Finished"].strip()
    # What only a person can say is left for them.
    assert not lines["How it went"].strip() and not lines["Page updated"].strip()


def test_a_run_that_breaks_is_recorded_as_failed(start):
    done, after, _it_ran = start(record(exit_code=3))
    assert done.returncode == 3 and "Status: failed" in after


def test_the_same_record_cannot_start_twice(start):
    _done, after, it_ran = start(record())
    it_ran.unlink()
    done, _after, it_ran = start(after)
    assert done.returncode == 2 and "already started" in done.stderr
    assert not it_ran.exists()
