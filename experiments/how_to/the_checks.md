# The checks

A rules file is guidance. These checks catch what guidance misses.

## Inside Claude Code

Three checks run by themselves in every Claude Code session started in this repository, or in the folder above it.

| When | What the check does |
|---|---|
| A session starts | Reminds the agent where the rules and the tracker page are, and lists runs still marked as running |
| Before a command runs | Stops a run that has no written record. See `start_a_run.md` |
| Before a session finishes its turn | Sends it back if a run's record has no page entry, or a run has ended and isn't on the page yet |

The launcher, `scripts/start_run.py`, asks for the same record before a run, and it works outside Claude Code too. See `start_a_run.md`.

They're a strong nudge, not a lock. Claude Code lets a session finish once the last check has sent it back eight times in a row.

If a check stops you, fix the record. Don't work around the check.

### Turning them on

Claude Code reads its checks from a file named `.claude/settings.json` in the folder a session starts in. Two ready-made copies are kept in `checks/`, one for each folder a session might start in. Brandon turns the checks on by copying them into place, once, in the Mac mini's Terminal:

    cd ~/Dev/Github/stratego && mkdir -p .claude phase_19_onward/.claude && cp phase_19_onward/experiments/how_to/checks/settings_for_the_folder_above.json .claude/settings.json && cp phase_19_onward/experiments/how_to/checks/settings_for_this_repository.json phase_19_onward/.claude/settings.json

A chat on claude.ai can't do this step for him. Its tools aren't allowed to write inside a `.claude` folder.

To turn the checks off, remove the two `settings.json` files.

### Testing them

The scripts are in `checks/`. This tries them on made-up cases and changes nothing:

    python3 experiments/how_to/checks/test_the_checks.py

## The morning check

A scheduled task in the Claude app. Each morning it compares this folder with the tracker page and lists, on the page's Overview, anything the folder has and the page lacks. Its steps are in `morning_check.md`. It only runs while the Mac mini is awake with the Claude app open.
