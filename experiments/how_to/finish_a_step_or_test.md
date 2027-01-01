# Finish a step or a test

A step or test isn't done until three things are true.

## 1. Its scores are saved in its folder

`scores.csv`, with one row for each AI, opponent and kind of board:

    ai_version,opponent,boards,games,wins,draws,losses,score_percent,run,date
    boards_c_run_1,strategic,new,4000,2100,150,1750,54,2027-01-03_exam_boards_c,2027-01-03

The score counts a draw as half a win. Use the plain names from the tracker page for AIs, opponents and boards.

## 2. Its entry on the tracker page is filled in

- **Results:** the outcome in one line, what happened, what it means, and a table of scores by opponent.
- **Notes:** every file, with a link when it's on GitHub and the place when it isn't.
- **The timeline entry:** what was found, what it means, and where the raw files are.
- **The scoreboard:** one row for a new version.

## 3. Brandon has a decision to click

Post it on the page's Overview, with 2 to 5 answers. Set the step's state to `results_in`.

## Then

Write `result.md` in the folder: what happened, and once he has decided, what he decided and when.

## Results are never rewritten

If something turns out to be wrong, add a new dated line saying what was wrong and what's right, on the page and in `result.md`. Leave the old text as it is.
