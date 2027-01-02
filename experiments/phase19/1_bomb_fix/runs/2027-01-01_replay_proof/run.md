# Replaying saved games to prove the bomb hint is gone

What: Replay 1,000 of October's saved games with hidden bombs, flags and sergeants swapped, and check that the watching player sees exactly the same. Also compare this code with the code from before the fix, and with the laptop game's copy. No AI plays and nothing is trained.
Why: Step 1 passes only if every bomb swap, in every game we replay, looks exactly the same to the AI. It also has to leave the version Brandon plays now unchanged, and match the laptop.
Command: .venv/bin/python scripts/phase19_bomb_fix_proof.py --before f436ca1 --laptop 4d57c98 --out experiments/phase19/1_bomb_fix/runs/2027-01-01_replay_proof
Big files go to: none. The saved games it reads are in /Volumes/Brandon_Washington/stratego_phase19/two_rules/games.jsonl
Started: 2027-01-01 19:29
Page entry: log/2027-01-01-4-bomb-fix
Status: finished
Finished: 2027-01-01 19:30
How it went: It passed. With the fair notes, none of the 12,000 bomb swaps could be seen, including the 5,499 where the old hint could have shown. With the old notes, the same check found the hint 978 times out of 978. Older AIs see exactly what they saw before, and the laptop's copy matches, in 1,000 games out of 1,000. The numbers are in proof.json.
Page updated: yes
