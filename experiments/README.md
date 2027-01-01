# Experiments: Phase 19 onward

Everything the project has done since Phase 19 opened is kept here. Phases 1 to 18 are in `phases_1_to_18/`, a closed folder beside this repository on the Mac mini. On GitHub they are under the marker `end_of_phase_18`.

## Where the written record is

The written record is the Stratego AI tracker page on claude.ai, which is private to Brandon. It holds the plan, his decisions, his notes, and what each result means. This folder doesn't repeat it. There is no logbook, scoreboard or "what's next" file here.

This folder holds what the page points to: plans saved when Brandon said go, run records, scores and result write-ups.

## The layout

    experiments/
      how_to/                  one short page for each procedure, and the checks Claude Code runs
      phase19/
        1_bomb_fix/            one folder for each step of the plan
        2_new_basics/
        3_self_play/
        4_setup_model/
        5_together/
        6_long_game/
        other_tests/           Phase 19 only: tests outside the six steps, and October's replaced plan

Phase 20 gets a `phase20/` folder when Brandon approves its plan. From Phase 20 on, a phase folder holds numbered step folders only:

- A test that isn't in the plan becomes the next numbered step once Brandon says yes.
- If a step's plan is replaced after his go, the old plan file stays in the step's folder, with its date and the word "replaced" in its name.

## Inside every step or test folder

| File | What it is | When it's written |
|---|---|---|
| `plan.md` | The plan Brandon approved | When he says go. Nobody edits it afterward |
| `runs/<date>_<name>/run.md` | What one run was, why, and how it went | Before the run starts, and finished when it ends |
| `scores.csv` | One row for each AI, opponent and kind of board | When an exam finishes |
| `result.md` | What happened and what Brandon decided | When the step or test finishes |

A folder only has the files that exist so far. A test that ran before this layout existed has a short `README.md` saying where its files are.

## Where big files go

Models and practice games are too big for GitHub. They go on the external drive, in a folder with the same name as here:

    /Volumes/Brandon_Washington/stratego_phase19/<the same folder name>/
    /Volumes/Brandon_Washington/stratego_phase19/best_versions/      one plainly named file for each version worth keeping

Each `run.md` says where its big files are.

## What never goes on GitHub

This repository is public. Brandon's own games against the AI, his notes and trained models stay off it.

## Names

Folders and files are named for what they are, in plain words, like `2_new_basics` or `2027-01-02_boards_a_run_1`. No codes.

## Why it's set up this way

Brandon decided this on December 31, 2026, in answer to 16 questions:

1. The tracker page is the master copy of the written record. Scores, games, models and run logs stay in the project folder.
2. Agents can fill in every part of a step on the page directly. The plan he approves is also saved here as a file.
3. This layout: a plan, runs, scores and a result for each test, with no second copies of the page.
4. Only October's plan and results moved into these folders. The December 29 test scripts stayed in Google Drive, and the experiment notes stayed in the Stratego project on claude.ai.
5. Plans, result write-ups and score files may be published here. His notes and his games may not.
6. Three things get a second copy: his games, every AI version he keeps, and his words on the page. The originals stay on his own computers.
7. A rules file, `CLAUDE.md`, sits one folder above this repository and holds the working rules.
8. Four rules for every agent. A test isn't done until its scores are saved, its page entry is filled in and he has a decision to click. The plan is saved as a file when he says go. Results are never rewritten. Anything asked in chat also goes on the page's Overview.
9. Three checks: inside Claude Code, a morning check, and a one-time test that Claude Code can update the page. No launcher for now.
10. The page gained links to raw files and a list of other tests. It didn't get Draft or Approved marks, or a list of procedures.
11. Scores against each opponent go in each step's Results. The scoreboard stays at one row for each version.
12. He writes his own notes on the page, in his notes folder, or by telling an agent.
13. Older plans are marked as replaced, the page's History ends at Phase 18, and the question about walled-in flags was closed.
14. A phase is one plan. Phase 20 starts when he approves the next plan.
15. The test of 100 random bot styles is set aside.
16. He asked to see the full list of changes first, and approved it the same day.

## Changed on January 1, 2027

Brandon split the project into two folders, in answer to nine questions:

1. This repository is now the folder `phase_19_onward`. Phases 1 to 18 are in `phases_1_to_18`, beside it. The name `gpt_agent` is gone.
2. The tests of the code stay here, with the tests of the setup library and of Phase 8's training. The 67 test files that check old records went to the old folder.
3. The old folder keeps a frozen copy of the code and the tests, so it still runs by itself.
4. The few old files the code still reads were copied here, to where the code looks for them. The repository's `README.md` lists them.
5. `stratego_project_docs` is now `design_docs`. Its three history files went to the old folder.
6. `other_tests` now also holds October's replaced plan. Both are for Phase 19 only. Later phases have numbered steps only.
7. On GitHub, the marker `end_of_phase_18` keeps everything from Phases 1 to 18, and the old folders left the `phase19` branch.
