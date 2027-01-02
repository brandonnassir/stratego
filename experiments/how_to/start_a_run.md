# Start a run

A run is anything that trains an AI, makes practice games, or plays exam games.

## Before it starts

1. Make its folder: `experiments/phase19/<step or test>/runs/<date>_<name>/`. Name it for what it is, like `2027-01-02_boards_a_run_1`.
2. Copy `run_record_template.md` into it as `run.md`. Fill in What, Why, Command and "Big files go to".
3. Add a "started" entry to the tracker page's timeline. Put its id after `Page entry:`.
4. Start it with the launcher. It refuses if What, Why, Command or Page entry is empty. Otherwise it runs the line after `Command:` and fills in Started, Status and Finished:

       .venv/bin/python scripts/start_run.py experiments/phase19/2_new_basics/runs/2027-01-02_boards_a_run_1

## When it ends

5. In `run.md`, fill in "How it went". The launcher has set Status to `finished`, `failed` or `stopped`, unless the Mac went down in the middle. Then set it yourself.
6. Finish the timeline entry on the page. Then write `yes` after `Page updated:`.

## If the page can't be reached

Write `could not, because <reason>` after `Page entry:` or `Page updated:`. The morning check will list it on the page.

## A quick check

A quick check that makes nothing worth keeping doesn't need a record. Start it with `RUN_RECORD=quick_check` in front.

Claude Code also stops a run that has no record. See `the_checks.md`. To start a run there without the launcher, put `RUN_RECORD=<the run's folder>` in front of the command.
