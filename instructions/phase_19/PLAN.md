# Phase 19 plan: goals 0 and 1

Approved 2026-10-14, with the four answers folded in below. The running record
of what was built and what came out is `reports/phase19/LOG.md`.

## How we work

Hypothesize (you) -> Build (me) -> Run (me) -> Interpret (both) -> Next step (you).

- One branch, `phase19`. I make the commits.
- One running log, `reports/phase19/LOG.md`: one entry per build and per run, in
  plain words with small tables.
- Names say what things are. Runs are named after the fix under test:
  `two_rules`, then `setup_models_warm_start`, then `self_play`.
- No gates or thresholds decided in advance. After each run you decide the next step.
- Only `gpt_agent/` and the external drive are in scope. Big files go to
  `/Volumes/Brandon_Washington/stratego_phase19/`; the repo gets code, the log and
  small result files. Nothing from webapp3 or from your own games is used.

The four goals:

0. a baseline opponent;
1. the two-square rule and the continuous-chasing rule;
2. a Phase 8-style warm start where the model and the static opponents each get a
   setup model that co-adapts during training;
3. if 2 works, 100% self-play.

This file covers 0 and 1.

## Goal 0: the baseline opponent

**The Phase 8 warm-start model is the baseline** (your answer 1). Goal 2 produces
the same kind of model with two changes, the new rules and the setup models, so
Phase 8 against the new model compares the method with and without the changes.

The file is `checkpoints/phase8/agent07/warmstart_eval.pt`: Phase 8's own
evaluation export, whose weights are bit-identical to the accepted
`checkpoints/phase8/warmstart_c1_v1.pt`. The accepted file itself is a training
file the current model loader cannot read.

**How a comparison is played.** "A vs B" means:

- the 1,000 baseline boards: 800 setups from the library's test split plus 200 from
  its validation split, none ever used in training (your answer 4). Each board pairs
  two of these setups, and every setup is the red army once and the blue army once;
- each board played twice with the colours swapped, so 2,000 games (your answer 3);
- greedy moves (each side plays its highest-scoring legal move), so every game is
  reproducible;
- 200-move battleless limit and 4,000-move cap, under whichever rules the run uses;
- scored as an effective win rate: wins plus half the draws, divided by games, with
  the plain win / draw / loss counts. Differences under about 0.03 are noise.

## Goal 1: the two rules

Both rules come from the paper's Appendix A. They bind both players, the
handcrafted bots and every model. A player with no legal move loses, as before.

**Two-square rule.** A piece may not cross the same boundary between two squares on
more than three consecutive turns of its owner. If a player's last three moves were
all made by the same piece and all crossed the same boundary, that piece may not
cross it again this turn. Moving another piece, or moving the piece somewhere else,
resets the count. A Scout's long move crosses several boundaries, and each counts.
An attack is never blocked, and an attack also resets the count: the rule exists to
stop shuffling, and an attack is not shuffling.

**Continuous-chasing rule** (your answer 2: the version that makes the most
practical sense). A *threat* is a move that puts a piece next to an opponent's
piece. An *evade* is a move that takes a threatened piece away from the piece that
threatened it. A *chase* is threat, evade, threat, evade, without a break. The
chasing player may not make a threat that recreates a position already seen during
the chase, except a move straight back to the square the piece left on the chaser's
previous turn (that back-and-forth is then limited by the two-square rule). Any
other move ends the chase and clears its history.

The difference you asked about: the stricter version only counts a chase when the
*same* chasing piece pursues the *same* piece the whole time. A player could then
escape the rule by alternating two chasing pieces, which recreates exactly the
endless loop the rule exists to stop. So the chase here may use any pieces. It
still only bites when a position actually repeats, so ordinary play is unaffected.

A *position* means which piece stands on which square, plus whose turn it is.
Pieces are told apart by identity (each physical piece), never by their hidden
rank, so the rule never depends on information a player is not allowed to see.

### What gets built

1. A second rules identity, `stratego_project_v2` (both rules on), next to the
   existing `stratego_project_v1` (both off). Every game records which one it used,
   and old games replay exactly as before.
2. The two-square check in the engine's legal-move generation, using the last 16
   moves the engine already keeps.
3. Chase tracking in the game state, saved and restored with the game.
4. The model loader accepts both rules identities, so a model trained under the new
   rules in goal 2 can be loaded. The models need no new inputs: they already see
   the last 16 moves, and the engine's legal-move list stops them playing an illegal
   move.
5. Tests for every case, plus proof that old-rules play is unchanged.

### What runs (run name: `two_rules`)

All on the 1,000 baseline boards, greedy moves, under old rules and new rules.

| games | count per rule set |
|---|---|
| Phase 8 vs itself | 1,000: each board once, since swapping colours would replay the identical game |
| Phase 8 vs the handcrafted bots | 2,000: each board twice with colours swapped, against one of nine bots assigned in turn by board |

Phase 9 was dropped with your answer 1. The bot games replace "Phase 8 vs Phase 9"
as the strength reading: they show whether the new rules cost Phase 8 anything,
since it never trained under them.

For each: effective win rate, win / draw / loss counts, the draw-by-move-limit
rate, average game length, how often a side lost because the rules left it no legal
move, and how often each rule blocked the move Phase 8 wanted to play. Under the old
rules the same counters say how often Phase 8's actual move would have broken each
rule.

### What comes back

- Commits on `phase19`: the rules, the tests, the comparison code.
- Log entries for the build and the run, with the numbers.
- The result of Phase 8 under the new rules is the baseline that goal 2's model is
  measured against.

Then you decide whether to go to goal 2.
