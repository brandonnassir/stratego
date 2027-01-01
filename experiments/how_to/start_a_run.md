# Start a run

A run is anything that trains an AI, makes practice games, or plays exam games.

## Before it starts

1. Make its folder: `experiments/phase19/<step or test>/runs/<date>_<name>/`. Name it for what it is, like `2027-01-02_boards_a_run_1`.
2. Copy `run_record_template.md` into it as `run.md`. Fill in What, Why, Command and "Big files go to".
3. Add a "started" entry to the tracker page's timeline. Put its id after `Page entry:`.
4. Start the run with its record in front of the command:

       RUN_RECORD=experiments/phase19/2_new_basics/runs/2027-01-02_boards_a_run_1 .venv/bin/python scripts/phase19_train_basics.py --boards A

## When it ends

5. In `run.md`, set Status to `finished`, `failed` or `stopped`. Fill in Finished and "How it went".
6. Finish the timeline entry on the page. Then write `yes` after `Page updated:`.

## If the page can't be reached

Write `could not, because <reason>` after `Page entry:` or `Page updated:`. The morning check will list it on the page.

## A quick check

A quick check that makes nothing worth keeping doesn't need a record. Start it with `RUN_RECORD=quick_check` in front.

Claude Code stops a run that has no record. See `the_checks.md`.
