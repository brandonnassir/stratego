# Step 2: New basics: learn by copying bots

Phase 19 of the Stratego AI project.

Brandon approved this plan on December 31, 2026. It was saved from the tracker page that day, word for word.
Nobody edits this file afterward. If the plan changes, the change is recorded on the tracker page, under Notes, in "Changes to the plan".

## Question

Which starting boards teach a new AI best?

Before every game, both sides arrange their 40 pieces, and some arrangements are much stronger than others. The AI learns from thousands of games that start from the boards we give it, so those boards shape what it learns. We want to find the kind that produces the strongest beginner, and whether it helps to see more flags walled in by bombs.

### What "boards" means
Where all 40 pieces stand when a game starts. The big difference between kinds of boards is how often the flag is walled in, with a bomb on every open side.

### How this fits the whole project
Step 1 gives us a fair game without the bomb hint. This step trains a beginner in that game. The best beginner moves on to step 3, where it learns by playing itself.

## Why

The AI needs the basics before it can learn much from playing itself, and boards have mattered more than anything else we've tried.

A brand-new AI knows nothing, so learning only by playing itself would be slow on one computer. Copying good bots gets it to a decent level in about an hour. We have to do this again because the older versions trained with the bomb hint in the game. Starting over is also the best time to improve the boards: only 18% of the flags in your library are walled in, and walling in the flag has given the biggest boost we've seen.

### What was done before
- **Phase 8, August 15 to 16.** The nine bots and the random-move player played 28,000 practice games, all on your library boards. A new AI learned by copying Strategic, Tactical and Basic, with Basic counting half. Training took about an hour.
- **Later versions.** Phases 9 and 14 built on that AI, so they also trained with the bomb hint in the game. Phase 8 never learned to use the hint. The later ones did.
- **Phase 18, September.** One player spent half its training on near-random boards.

### Past results with numbers
**How strong Phase 8 was**

| Opponent | Score | Games |
|---|---|---|
| Strategic | 44% | 1,024 |
| Tactical | 47% | 1,024 |
| Basic | 68% | 512 |
| All nine bots | 71% | 2,000 |

**Changing only the AI's boards, with no new training**

| Boards it played from | Phase 8 | Current version |
|---|---|---|
| Fully random | 27% | 58% |
| Your library | 45% | 76% |
| Random, flag walled in at the back | 65% | 94% |

> Scores against Strategic, 300 to 400 games each, give or take about 5 points. A draw counts as half. The bomb hint was hidden for the current version.

**Training on near-random boards (Phase 18).** It matched Phase 8 on familiar boards, 45% each, and did a little better on unfamiliar ones, 47% against 42%. That was 1,184 games each and one training run, so treat it as a hint.

### What the paper did
- Its AI walled in the flag about two-thirds of the time. Board C copies that share.
- When its authors trained a version on fully random boards, its progress flattened. They ran that test once.
- It learned by playing itself from the start and never copied bots. It also had far more computing power, so copying is our shortcut.

### Reasons for and against
**For**

- It gives us a clean start without the bomb hint.
- Boards are the biggest lever we've found.
- Each run takes only about an hour.

**Against**

- Copying can only make the AI about as good as the bots it copies.
- The best boards against bots may not be the best against you.
- Several things change from Phase 8 at once, so we can't tell which one caused a difference from Phase 8.

### Which of your complaints this targets
That it plays poorly against setups it hasn't seen. The shuffling is handled by the two anti-stalling rules, which this step trains with for the first time. The predictable play and the reckless 10 are for later steps.

## What we do

Train ten beginners on bot games. Within each test, only one thing changes.

Your bots play thousands of practice games against each other. A new AI studies those games and learns to copy the moves of good bots. We do this ten times, with ten separate AIs. Test 1 changes only the boards, and test 2 changes only which bots get copied. That way, if one AI does better, we have a good idea why.

### Test 1: Which boards teach best?
Every version copies only Strategic and Tactical. Only the boards change.

| Boards | Flags walled in | Runs |
|---|---|---|
| **A** Your library | 18% | 2 |
| **B** Fully random | Almost none | 2 |
| **C** Random with walls added | About two-thirds | 2 |
| **D** Half library, half random | About two-thirds | 1 |
| **E** Random, all walled in | 100% | 1 |

### Test 2: Does copying more kinds of bots help?
Two more runs copy all nine bots equally, on board C. We compare them with the two C runs from test 1, which copied only Strategic and Tactical.

This is for your own insight. It doesn't decide the winning boards.

### How the practice games are made
- All nine bots and the random-move player play each other. No bots are held back.
- Draws aren't limited, but we count them. In Phase 8, 34% of the practice games were draws.
- Before training, Claude replays the saved games to look for illegal moves, wrong results, the wrong share of walled-in flags or any trace of the bomb hint.

### The two anti-stalling rules
- **Two-move rule.** A piece can't cross the same line between two squares more than three turns in a row. Attacks are always allowed.
- **Chasing rule.** You can't keep chasing a piece in a way that repeats a position already seen in that chase. The one exception is moving straight back.

### Why some boards are trained twice
The same training gives a slightly different AI each time. A second run shows how much of a gap is just luck. If D or E comes out on top, it gets a second run too.

### How long it takes
About 11 hours of training, plus 1 to 2 hours of exams. The winner gets no extra training run, because each trial is already as long as Phase 8's full training.

## How we judge it

Every version takes the same exam. You pick the winner.

All ten AIs play the same opponents on the same new boards, so the comparison is fair. We compare their scores and check that any gap is bigger than luck could easily explain. Then you look at the results and pick the winner, which takes a longer final exam.

### The exam for all ten versions
2,000 games against each of the nine bots and Phase 8, on new boards that none of them trained on. Each pair of boards is played twice with sides swapped, so neither side gets lucky with better boards. Every opponent gets its own score.

### The final exam for the winner
4,000 games against each opponent on new boards, then 4,000 more on familiar boards. The two are reported separately. A big gap between them would mean it relies on boards it knows. A separate Claude session marks it.

### How big a gap counts
For A, B and C, two runs add up to 4,000 games per opponent, enough to spot a gap of about 3 points. D and E have 2,000, enough for about 4 points.

The gap also has to be clearly bigger than the difference between two runs of the same kind. Otherwise, call it a tie.

## What to expect

A beginner around Phase 8's level, about 71% against the nine bots. It won't beat you yet.

This step repeats what Phase 8 did, but with a fair game and a choice of boards, so a similar score is the safest guess. Better boards might add a few points. The bigger jump should come in step 3. Last time, that kind of training took the score against Strategic from 44% to 81%.

### Claude's guess, written before the runs
- **Test 1:** C or D does best and B does worst, because B almost never shows a walled-in flag. The gaps may be only a few points.
- **Test 2:** copying all nine does worse, because the weaker bots are weaker teachers.

### What would be a surprise
B winning. That would support starting on fully random boards, which was your first idea.

### What this can't tell us
- How hard the AI is for you to beat. Only your own games show that.
- Whether variety in opponents helps. Test 2 is about who the AI copies. Step 3 tests opponents.
- If copying all nine loses, whether variety hurt or the weaker bots were just poor teachers.
