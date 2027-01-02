# Step 1: Bomb fix. What happened

Finished on January 1, 2027. Brandon's decision is at the bottom.

The bomb hint is gone. In every game we replayed, the AI saw a hidden bomb exactly as it saw a hidden sergeant.

## What changed in the game

Every piece that stood next to an enemy and didn't attack now gets the same note, bombs and flags included. Games under the new rules, the ones with the two anti-stalling rules, have the fair notes. Games under the old rules keep the old notes, so everything saved before still replays the same.

Each AI is shown the notes it was trained on. Saved models carry a label that says which. In a shared game, an older AI gets the old notes and a new one gets the fair ones. The main exam code refuses to play an AI that would get the wrong notes.

## The proof

Each game was replayed twice: once as it happened, and once with pieces swapped that the watching player never got to identify. Everything that player could see was compared after every move. The games were 1,000 of the 3,000 that October's test saved under the new rules, picked at random.

| Swap | Swaps | Where the old hint could have shown | Seen by the AI |
|---|---|---|---|
| A hidden bomb and a hidden sergeant | 12,000 | 5,499 | 0 |
| The flag and a hidden sergeant | 2,000 | 810 | 0 |
| All the hidden pieces shuffled | 1,632 | 586 | 0 |

To be sure the check works, 142 of the games were also replayed with the old notes. It found the hint in 978 of the 978 swaps where the hint could show, and nowhere else.

## Did anything else change?

| Compared | Games | Exactly the same |
|---|---|---|
| Old rules, before and after the fix | 1,000 | 1,000 |
| New rules with the old notes, before and after the fix | 1,000 | 1,000 |
| The old notes, here and on the laptop | 1,000 | 1,000 |
| The fair notes, here and on the laptop | 1,000 | 1,000 |
| A fair game as an older AI sees it, and the same game with the old notes | 1,000 | 1,000 |

- **Tests:** 5,891 of 5,895 pass and 2 are skipped. The 2 that fail are in `test_phase10_contract.py`, and they failed the same way before the fix. One small change came after that full run, to an older AI's player. The 2,900 tests closest to it were run again and passed. The rest were run again later that evening, before this was saved to GitHub, and only the same 2 failed.
- **The version Brandon plays now:** it picked the same moves with either kind of game, in a small check with its real models.
- **The laptop's packing tool:** it accepted a made-up new version, played 4 quick games with it, and read its notes as fair. Nothing was sent to the laptop.

## The launcher

`scripts/start_run.py` starts a run from its written record, and refuses if the record doesn't say what the run is and why. The proof above was started with it.

## What this doesn't show

- Whether the next AI will handle bombs well. Step 2 starts to show that.
- Every possible game. The saved games are Phase 8 against itself and against the nine bots.

## Good to know for step 2

- Practice games have to be played under the new rules. Games under the old rules still have the hint.
- The code that saves practice games for training doesn't accept the new rules yet. Step 2 has to add that first.

## Files

- The run: `runs/2027-01-01_replay_proof/`, with every count in `proof.json`
- The proof: `scripts/phase19_bomb_fix_proof.py`
- The fix: `stratego/engine/behavior.py`, `legal_moves.py` and `constants.py`
- The tests: `tests/information_security/test_bomb_hint.py` and `tests/search/phase15/test_old_notes.py`

## What Brandon decided

On January 1, 2027, Brandon decided that step 1 is done and can go on GitHub.
