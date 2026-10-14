# Phase 19 log

One entry per build and per run, newest last. Plan: `instructions/phase_19/PLAN.md`.

---

## 2026-10-14 · Phase 19 opened

**Setup.** Branch `phase19` starts from `phase18/g3-stage6b-harness` at `7f4eeaf`,
which holds all of the Phase 18 code including the G3 harness and the addenda. The
one stale uncommitted file in the working tree, a rebuild of
`reports/phase13/phase14_launch_manifest_v1.json` from 2026-08-21, was set aside
with `git stash` (message starting "stale rebuild of"); nothing was deleted.

**Phase 18 records.** `STATUS.md` and `PHASE_HISTORY.md` still say Gate G3 was never
started. In fact it ran and failed on 2026-09-04 (+0.003 effective win rate against
a +0.05 margin), followed by eight informal operator addenda. A short dated note
saying so now sits at the top of `STATUS.md` and in section 14 of both files; the
old text is left as written.

**Your answers to the plan.**

1. Phase 8 is the baseline. Phase 9 is dropped.
2. Chasing rule: use the version that makes the most practical sense. Chosen and
   explained in the next entry.
3. 1,000 boards, 2,000 games per comparison.
4. Boards come from the held-out setups: all 800 of the test split plus 200 of the
   validation split.

---

## 2026-10-14 · Two rules built

**What changed.**

- A second rules identity, `stratego_project_v2`: the old rules plus the two-square
  rule and the continuous-chasing rule. `stratego_project_v1` is untouched and stays
  the identity of every model trained so far. Presets: `TRAINING_RULES_V2`
  (100-move battleless limit) and `EVALUATION_RULES_V2` (200).
- Both rules live in one new file, `stratego/engine/repetition_rules.py`. The engine
  asks it which moves to remove for the player about to move; nothing else in the
  engine changed behaviour.
- The game state carries the chase history, and it is saved, restored and replayed
  with the game.
- The model loader now accepts a model trained under either rules identity.

**How the rules were settled where the paper is silent.**

- *Two-square rule:* the fourth consecutive crossing of the same boundary by the same
  piece is illegal. An attack is never blocked, and an attack restarts the count: the
  rule is there to stop shuffling, and an attack is not shuffling. A side effect is
  useful: since no attack is ever illegal, the model's input planes that describe
  "attacks you could have made" mean exactly what they did before, so the model's
  input format does not change.
- *Continuous-chasing rule:* a chase may use any pieces. The stricter reading (one
  chasing piece after one chased piece) can be dodged by alternating two chasing
  pieces, which is exactly the loop the rule exists to stop. The rule only bites when
  a position actually repeats during the chase, so ordinary play is unaffected.
  Threat and evade are the engine's existing definitions, the same ones that feed the
  model's input, so the project holds one definition of each.
- *Position:* which piece stands on which square, plus whose turn it is. Pieces are
  told apart by identity, never by hidden rank, so a player's legal moves never
  depend on information they are not allowed to see. A test permutes the hidden ranks
  of the opponent's pieces and confirms the legal moves do not change.
- *A player whose every move is blocked by the rules loses,* exactly as a player whose
  pieces cannot move.

**Old rules are unchanged.** Before touching the engine I recorded a fingerprint of
300 random games and 20 mid-game snapshots under the old rules. After the change all
of them are byte-identical. A new test pins the moves of 30 seeded random games,
computed from the untouched Phase 18 engine.

**Tests.** 22 new rule tests (`tests/engine/test_repetition_rules.py`) cover: the
fourth crossing illegal and the third legal; the count restarting; attacks never
blocked; Scout long moves; blue bound as well as red; a player stranded by the rule
losing; a full lap of a chase around a lake making the 13th threat illegal; the
return-move exception, then the two-square rule stopping the same back-and-forth; a
chase ending when the chaser or the chased does anything else; hidden ranks never
changing legality; snapshots and replays keeping the chase; random games under the
new rules finishing and replaying exactly. One existing test changed: it used
`stratego_project_v2` as its example of an invalid rules name, and now uses a name
that does not exist.

**Full test suite.** 7,819 passed, 4 failed, 7 skipped. None of the four failures
comes from this change:

- three Phase 14 storage tests grade the real internal disk against a 120 GB
  free-space line, and the internal disk has 87 GB free today;
- the Phase 14 supervisor test has a deadline of 2026-09-08 written into it and has
  failed since that date.

Two older guards check that the engine files are byte-for-byte the ones Phase 14 and
the Phase 18 G2 confirmation ran with. This change edits those files on purpose, so
the guards now skip, with the reason written in the test, only when the files that
moved are exactly the ones this change edited. Any other change still fails them.
Those runs remain reproducible from their own commits.

**Not done yet, on purpose.** The training-data format (the file format that stores
games and snapshots for supervised training) still accepts only old-rules games. Goal
2 needs it to store the chase history too; that belongs with the goal 2 build.

**Phase 8 file.** The accepted Phase 8 model, `checkpoints/phase8/warmstart_c1_v1.pt`,
is a training file the current model loader cannot read, so the runs use Phase 8's own
evaluation export, `checkpoints/phase8/agent07/warmstart_eval.pt`, whose weights are
bit-identical. Its checksum differs from the one written in `stage_export.json`
because Phase 8's quick rerun rewrote the file four minutes later with the same
weights; `stage_export_quick.json` records the checksum on disk, and the weights'
own digest (`65492b5a…`) matches both records.

---

## 2026-10-14 · Run `two_rules`

**Question.** How do the two new rules change the Phase 8 model's games, and do they
cost it strength, given that it never trained under them?

**What ran.** 6,000 games in 2.4 minutes on 10 CPU workers, on the 1,000 baseline
boards, with Phase 8 playing greedily. Old rules are `stratego_project_v1`, new rules
are `stratego_project_v2`; both use the 200-move battleless limit.

- Phase 8 against itself: each board once, 1,000 games per rule set. Swapping colours
  would replay the identical game.
- Phase 8 against the bots: each board twice with colours swapped, against one of
  nine handcrafted bots taken in turn by board, 2,000 games per rule set.

**Phase 8 against the bots.** Intervals are 95%, paired by board.

| | old rules | new rules | new minus old |
|---|---|---|---|
| Phase 8 effective win rate | 0.709 | 0.709 | 0.000 [−0.010, +0.010] |
| draws, all by the 200-move limit | 6.5% | 4.7% | −1.8 points [−2.8, −0.8] |
| average game length, in moves | 227 | 220 | −6.6 [−10.5, −2.6] |

**Phase 8 against itself.**

| | old rules | new rules |
|---|---|---|
| red wins / blue wins / draws | 506 / 491 / 3 | 504 / 492 / 4 |
| average game length, in moves | 179 | 179 |

**How often the rules touched Phase 8.**

| | against itself | against the bots |
|---|---|---|
| old rules: Phase 8 moves that would break the two-square rule | 0.75 per 1,000 | 2.8 per 1,000 |
| new rules: Phase 8's preferred move blocked by the two-square rule | 0.45 per 1,000 | 0.51 per 1,000 |
| games with at least one blocked Phase 8 move | 50 of 1,000 | 71 of 2,000 |
| moves blocked by the chasing rule | none | none |
| games lost because the rules left no legal move | 1, Phase 8 | 2, both the draw-seeking bot |

Under the old rules the count is higher because once Phase 8 starts shuffling it
keeps going, and every further crossing counts; under the new rules it is stopped at
the fourth.

**The bots.** Under the old rules 9.0% of the bots' moves would have broken the
two-square rule. Under the new rules the rule removed options on 1.8% of their turns.
Their draws fell most where they shuffle most:

| bot | Phase 8 score, old | Phase 8 score, new | draws, old | draws, new |
|---|---|---|---|---|
| strategic_rule_based | 0.437 | 0.432 | 0 | 0 |
| tactical_rule_based | 0.450 | 0.450 | 0 | 0 |
| basic_heuristic | 0.592 | 0.592 | 1 | 1 |
| stress_scout_rush | 0.653 | 0.653 | 48 | 40 |
| stress_miner_rush | 0.691 | 0.671 | 53 | 32 |
| stress_berserker | 0.716 | 0.721 | 0 | 0 |
| stress_chaos | 0.901 | 0.901 | 0 | 2 |
| stress_draw_seeker | 0.946 | 0.971 | 24 | 13 |
| stress_information_miser | 0.991 | 0.987 | 4 | 6 |

Each bot played about 222 games per rule set, so a single bot's score moves by
about ±0.06 from noise alone.

**Checks.** All 6,000 games finished. 300 records sampled at random replay through the
engine to exactly the recorded ending.

**What this says.**

1. The rules work at scale and cost Phase 8 nothing: its score against the bots is
   unchanged to within ±0.01.
2. Phase 8 rarely shuffles in these games. About one move in 2,000 is blocked, in 5–7%
   of games, and it never repeats a chase.
3. The rules mainly change the bots, which shuffle constantly: fewer draws, shorter
   games.
4. The chasing rule never fired for Phase 8, and on 0.06 bot turns per 1,000. The
   loops in these games are back-and-forth moves, not chases.
5. Phase 8 loses to the two strongest bots, strategic (0.43) and tactical (0.45).

One scoping fact: these numbers describe Phase 8. The player in the web client is a
different system, a search over a Phase 14 model with a random element.

**Baseline for goal 2.** Under the new rules, Phase 8 scores 0.709 against the nine
bots on these boards. Goal 2's model will play Phase 8 head to head on the same 1,000
boards, 2,000 games, and the bot games give a second reading.

**Files.** Game records with full move lists:
`/Volumes/Brandon_Washington/stratego_phase19/two_rules/games.jsonl`. Summary:
`reports/phase19/two_rules_results.json`. Code: `scripts/phase19_two_rules.py`,
`stratego/evaluation/phase19/`.

**Your decision.** Whether to go to goal 2: a Phase 8-style warm start under the new
rules where the model and the bots each get a co-adapting setup model.
