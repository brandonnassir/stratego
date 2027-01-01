# The morning check

A scheduled task runs this each morning, while the Mac mini is awake with the Claude app open. It never changes a plan or a result, and it never deletes anything.

The project folder is `Dev/Github/stratego` on the Mac mini. This repository is its `phase_19_onward/` folder.

## 1. Compare the folder with the page

Read these from the page's database: `phase19` and any later phase, `log`, `scores` and `notes`.

List as missing:

- A step or test folder under `experiments/phase*/` that no step or test on the page names in its `folder` field.
- A run folder (`runs/*/run.md`) whose `Page entry:` is empty, says "could not", or names a timeline entry that isn't on the page.
- A run whose Status is finished, failed or stopped, while `Page updated:` isn't `yes`.
- A run still marked `running` that started more than two days ago.
- A `scores.csv` or `result.md` in a folder whose Results on the page still say nothing has been reported.
- Any file in `waiting_for_the_page/`, one folder above this repository.

Don't list `README.md` files, `how_to/`, or `2026-10-14_replaced_plan.md` in `phase19/other_tests/`.

## 2. Back up his words

Gather everything Brandon typed on the page: every document in `my_words`, every answer in `decisions`, and every filed note in `notes`. If it differs from the newest file in `notes/from_the_page/`, save it as `notes/from_the_page/<today>_your_words.md`. If nothing changed, save nothing.

## 3. File new notes from his notes folder

Look in `notes/`, but not in `notes/from_the_page/`. The file `notes/from_the_page/files_already_on_the_page.txt` lists the files already handled.

For each file that's new or has changed since that list:

- Add it to the page as `notes/<id>`, with his exact words as `text`, the file's name as `source`, and "the morning check" as `filed_by`.
- Set `about` to a step or test only if the file's name or first line says which one. Otherwise use the current phase.
- If the file isn't plain text, file one line saying the file exists and where it is.
- Add the file to the list.

## 4. Copy the versions he keeps

If `/Volumes/Brandon_Washington/stratego_phase19/best_versions/` exists, copy any file that isn't yet in Google Drive to `research_projects/stratego/best_versions/` there. If the drive isn't plugged in, say so under problems.

## 5. Write the result on the page

Set `status/morning_check`:

- `at`: the time.
- `missing`: a list of `{what, where}`.
- `did`: one line for each thing done.
- `problems`: anything that couldn't be checked.

Don't add a timeline entry, and don't mark anything as a big event.

## Never

- Never change a plan, a result, a decision, or anything in `my_words`.
- Never post his score against each AI version. That waits for his answer about hiding which version he plays.
- Never open his saved games.
- Never delete or move a file.
