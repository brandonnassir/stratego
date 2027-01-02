# Stratego AI

Brandon is building a Stratego AI he can't beat, on one Mac mini. It is inspired by *Superhuman AI for Stratego Using Self-Play Reinforcement Learning and Test-Time Search* (Sokota et al., 2025; arXiv `2511.07312`). It is a much smaller system, not a reproduction of that paper.

> **Before citing any number from this project:** most results are engineering results, measured on small sets of boards against fixed bots. They are not proof of strength against people.

## This folder is Phase 19 onward

On January 1, 2027, the project was split into two folders that sit side by side on the Mac mini.

| Folder | What it is |
|---|---|
| `phase_19_onward/` | This folder. The AI's code, its tests, and everything done since Phase 19 opened. It is what GitHub shows on the `phase19` branch. |
| `phases_1_to_18/` | Phases 1 to 18, closed. Reports, instructions, models, practice data and old scripts, with a frozen copy of the code and tests, so it still runs by itself. It is not on the `phase19` branch. On GitHub it is under the marker [`end_of_phase_18`](https://github.com/brandonnassir/stratego/tree/end_of_phase_18). |

Until that day, both lived in one folder named `gpt_agent`. An old path that starts with `gpt_agent/` now starts with `phases_1_to_18/`.

## Where the written record is

The plan, Brandon's decisions and what each result means are on the Stratego AI tracker page on claude.ai, which is private to him. This repository keeps the code and the files that page points to, under [`experiments/`](experiments/README.md): plans saved when he says go, run records, scores and result write-ups.

The working rules for every agent are in `CLAUDE.md`, one folder above this repository. The how-to pages are in [`experiments/how_to/`](experiments/how_to/README.md).

## What is in this folder

    experiments/     everything from Phase 19 on: plans, run records, scores, result write-ups
    stratego/        the game, the AI and its training code
    tests/           the tests of that code
    scripts/         the scripts Phase 19 uses
    design_docs/     the rules and designs the code follows
    data/            carried over: the library of starting boards
    checkpoints/     carried over: the models Phase 19 starts from
    reports/         carried over: definition files from Phases 7 and 8

## Carried over from Phases 1 to 18

These are copies. The originals are in `phases_1_to_18/`, at the same place under that folder. Here they sit where the code looks for them, so no code had to change.

| What | Where | On GitHub |
|---|---|---|
| The library of starting boards | `data/setups/` | Yes |
| Where Phase 8's practice games are | `data/warmstart_corpus_root.txt`. It names a folder in `phases_1_to_18/`. The games themselves were not copied | Yes |
| Phase 8's finished models | `checkpoints/phase8/` | No |
| Phase 9's model | `checkpoints/phase9/selfplay_c1_v1.pt` | No |
| The models inside the AI Brandon plays now | `checkpoints/phase15/` | No |
| The setup scorer from Phase 10 | `checkpoints/phase10`, a link to the external drive | No |
| A small model the tests use | `checkpoints/integration_model_v1.pt` | Yes |
| 26 definition files that the tests compare the code with | `reports/phase_7_data/` and `reports/phase_8_data/` | Yes |
| The settings of the AI Brandon plays now. Copied on January 1, 2027, for step 1 | `reports/phase15/phase15_search_handoff_v1.json` | Yes |

If the code asks for an old file that isn't here, it is in `phases_1_to_18/` at the same place. Copy it over. Don't move it, because that folder is closed.

New reports don't go in `reports/`. From Phase 19 on, results go in `experiments/`.

## Tests

    .venv/bin/python -m pytest -q

Use `.venv/bin/python`. A bare `python` may not have PyTorch.

The tests here check the code itself. On January 1, 2027, 67 of the 251 test files went to `phases_1_to_18/tests/`, because they check Phases 1 to 18's records against the code as it was then. They still run there.

Six test files read the setup scorer through the link to the external drive, `/Volumes/Brandon_Washington`. They fail if the drive isn't plugged in.
