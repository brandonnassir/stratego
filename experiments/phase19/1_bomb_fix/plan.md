# Step 1: Bomb fix

Phase 19 of the Stratego AI project.

Brandon approved this plan on January 1, 2027, with a yes on the tracker page's Overview. It was saved from the tracker page that day, word for word.
Nobody edits this file afterward. If the plan changes, the change is recorded on the tracker page, under Notes, in "Changes to the plan".

## Question

Can we remove the hint that tells the AI which hidden pieces are bombs?

When an enemy piece stands next to the AI and doesn't attack, the game writes a note: "could have attacked, but didn't." Bombs and flags can't attack, so they never get that note, and the missing note gives them away. We want to close that gap, so the AI knows only what a person at the board would know.

### How this fits the whole project
Every later step trains an AI inside this game. If the hint stays in, every new AI can learn to lean on it.

## Why

An AI that leans on the hint never really learns to deal with bombs.

The versions that learned by playing themselves picked up on the hint, including the one you play now. They look better at avoiding bombs than they really are. If we trained again without fixing this, the new AI could learn the same shortcut. Fixing it first means everything after it is built on a fair game.

### What was done before
- **Until December 29.** Nobody had noticed the hint. One of the project's own tests even treated it as correct.
- **December 29.** It turned up while checking your three complaints. Phase 8 ignores it, Phase 9 learned it a little, and Phase 14 learned it a lot.
- **December 30.** Your laptop game got the fix as a switch. New versions will use the fair notes. The current version keeps the old ones.

### Past results with numbers
The current version against Strategic, 400 games each, the first time it meets a piece that has never moved:

| What the AI sees | Attacks a bomb | Attacks other pieces | Score |
|---|---|---|---|
| The hint, as today | 16% | 64% | 85% |
| No notes for those pieces | 19% | 19% | 77% |
| Fair notes for every piece | 63% | 60% | 67% |

With fair notes, the old AI thinks nothing is a bomb and runs into them. That's why it has to keep the old notes, and why we need a new AI.

### What the paper did
Not checked yet. We don't know if its AI gets a similar note.

### Reasons for and against
**For**

- Every later step depends on it.
- It needs no training time.

**Against**

- Older versions still need the old notes, so the game has to keep both kinds.
- Comparing old and new versions takes more care, because each has to see its own kind.

### Which of your complaints this targets
None directly. We found it while looking into them.

## What we do

Give every piece the same note, then prove the hint is gone.

Claude changes one rule in the game's code. Every enemy piece that stood next to the AI and didn't attack gets the same note, bombs and flags included. Then we replay whole games to check that nothing gives a bomb away. No AI is trained in this step.

### Test 1: Is the hint gone?
Play the same game twice. The second time, a hidden bomb is swapped for a hidden sergeant, and everything else stays the same. The AI should see exactly the same thing both times.

### Keeping your laptop in step
Your laptop game already has this fix. Claude checks that both copies work the same way, so a new version plays on your laptop the way it trained.

### What else gets set up
- The new Phase 19 folders.
- A launcher that refuses to start a run unless someone has written down what it is and why.

### How long it takes
No training time. It's a code change and its checks.

## How we judge it

The AI must see no difference between a hidden bomb and any other hidden piece.

This one is yes or no. Either the two games look identical to the AI, or something is still giving bombs away. There's no score to interpret.

### What counts as a pass
Every bomb swap, in every game we replay, looks exactly the same to the AI.

### What else has to keep working
The project's other tests still have to pass. The one test that expected the hint gets changed.

## What to expect

The hint disappears completely. The version you play now won't change.

The same fix already worked on your laptop: across up to 200 replayed games, the swaps made no difference at all. You won't notice anything when you play, because the current version keeps its old notes.

### Claude's guess, written before the work
It works, because the same change already passed on the laptop.

### What would be a surprise
Finding a second hint somewhere else. A check of 214 pairs of positions on December 29 found no other leak.

### What this can't tell us
Whether the next AI will be good at handling bombs. That starts to show in step 2.
