# Stratego

Play Stratego against your AI in the browser. You can also play another person on your network, or watch two AIs play each other.

```bash
./run.sh              # you against the AI
./run.sh --lan        # also lets a second device on this wi-fi join
```

Then open <http://127.0.0.1:8000/>. `--port N` moves it, `--no-browser` stops it opening a tab.

## Your games

**Every game you finish against the AI is saved by itself**, one file per game in `my_games/`. A game you don't finish is never saved.

A saved game counts toward the score when it's a fair test:

- standard rules
- no moves taken back
- played on this computer
- not marked "Just practice"
- against an AI version, not one of the rule-based bots

Everything else is saved too, with the reason it doesn't count. The **My games** page shows the score for each version.

The plan is 10 games against the current version as a starting line, then 20 against each new one. The goal is that you win at most 2 of 20. After a counted game, the start page lines up the next one and switches your color, so red and blue stay even.

When a set is finished, the start page moves on to the next version, and that one's count starts at 0. Nothing is erased: the total at the top covers every game you've ever finished, and "My games" keeps the score against each version.

Your games score the AI. They are never training data, and every file says so.

If this laptop has the project's Google Drive folder, the games are copied there too, so the Mac mini can read them.

## New AI versions

Drop the file or folder into `ai_versions/`. The game notices, says what changed, tests it, and offers it as an opponent. `ai_versions/README.md` has the details.

## Two computers

The game lives on the `laptop-game` branch of <https://github.com/brandonnassir/stratego>, by itself, without the rest of the project. Don't merge that branch into the others.

To set it up on a second computer, from the project's `gpt_agent` folder:

```bash
git fetch origin laptop-game:refs/remotes/origin/laptop-game
git worktree add -b laptop-game webapp2 origin/laptop-game
echo "/webapp2/" >> .git/info/exclude    # keeps the project from listing the game as its own
cd webapp2
python3 get_models.py
./run.sh
```

To get the newest version on either computer, run `git pull` inside `webapp2`, then restart the game.

Three things stay off GitHub, because the project is public: your saved games, the trained models, and new AI versions you drop in. **Each computer keeps its own games and its own score**, so play counted games on one computer.

## Standard rules

- A game is a draw after 200 moves in a row without a fight.
- A piece can't cross the same line more than 3 turns in a row.
- Nobody can chase a piece around forever.

These are the project's `stratego_project_v2` rules, and they bind you and the AI alike. The old rules are still in the menu, but those games don't count.

## The bomb bug

The AI gets notes about the game, and one of them is "this piece stood next to an enemy and didn't attack". The engine never wrote that note for bombs and flags, because they can't attack. So a hidden piece without the note had to be a bomb or the flag, and the AI learned to use that.

The fix writes the note for every piece. It's on for the official board, for two-player games, and for every model trained after the fix. Models trained before it keep the old notes, because they learned to lean on them: in the December tests, taking the hint away dropped the current version from 85% to 67% against the toughest bot. So the version you play now still gets the hint. The first version trained with the fix won't.

`bomb_fix.py` is the whole fix, and `tests/test_bomb_fix.py` proves it.

---

# How it works

## Layout

```
webapp2/
  run.sh              starts the game
  my_games/           your finished games, one file each
  ai_versions/        drop new AI versions here
  for_the_mac_mini/   the script that packs a trained model for this folder
  tests/              run them after changing anything

  server.py           the web server and its addresses
  session.py          one game against the AI
  match.py            one game between two people
  spectate.py         two AIs playing each other
  opponents.py        one AI on one side of one game, with its own copy of the board
  views.py            what each player may see
  recorder.py         saves finished games and works out the score
  versions.py         finds new versions, works out what changed, tests them
  ai_player.py        turns a model file into moves, here or in a helper program
  own_code.py         runs a version that brings its own code
  bomb_fix.py         the bomb fix, switched on per AI
  get_models.py       finds the trained models on a computer that got this from GitHub
  catalog.py          names and descriptions for the menus
  setup_sources.py    where starting armies come from
  phase15.py          the current version
  phase12.py, neural.py, training_weights.py   earlier versions
  engine/             the game's rules, an exact copy from GitHub (see SOURCE.md)
  models/             earlier model files
  static/             the page itself
```

## Tests

From the folder above this one:

```bash
.venv/bin/python -m pytest webapp2/tests -q
```

They take a few minutes and use their own temporary folders, so they never touch `my_games/` or `ai_versions/`.

## The engine

Nothing here decides a rule. The engine in `engine/stratego/` does, and it's an exact copy of the project's code on GitHub. `webapp2/__init__.py` puts it first on the path, so the older `gpt_agent/stratego/` next door is no longer used by this game and wasn't changed.

| Question | Answered by |
| --- | --- |
| What is legal? | `stratego.engine.legal_moves.legal_actions` |
| What happened? | `stratego.engine.transition.apply_action` |
| What may this player see? | `stratego.engine.events.public_board_view` |
| What may this player be told? | `stratego.engine.events.filter_events_for_observer` |
| What can this player deduce? | `stratego.evaluation.policy.build_public_view` |
| What does the AI play? | `opponents.OpponentSeat`, for solo and watched games alike |
| How does taking back a move work? | `stratego.engine.snapshot` |

## A saved game

Each file in `my_games/` is one JSON object in the project's own format (`phase16_operator_game_v1`), so `stratego.evaluation.phase16.operator_log` can read it. It holds both starting armies, every move, how long each took, the result, the rules, whether it counts and why, and exactly which AI version played.

Before a game is saved it's replayed from its armies and moves. If the replay doesn't end the same way, it isn't saved and the page says so. A file is written completely or not at all, and a save that fails is tried again until it works or the game is closed.

Scores are kept per version fingerprint: a short code made from everything that affects how a version plays (model, look-ahead, varied moves, notes, boards and code). Changing its name or description doesn't change it.

## What a player may see

A browser is an untrusted observer, so the server only serialises products the
engine already declares observer-safe. An opponent piece is sent as
`{"piece_type": null, "hidden": true}` until the engine records a legal reveal
(combat, or a multi-square Scout move). Legal move targets are sent only while
the human is the acting player. `views.revealed_board` sees everything and
raises unless the game is already terminal.

There is one other full-information reader, and it exists because of who is
*not* in the room. `views.spectator_board` serves the watch mode, where both
sides are policies and no human holds a seat, so there is nobody a position
could be concealed from. It is still built without reading `state.pieces`: each
player's own observer-safe view already names that player's own pieces, so
merging red's view and blue's view by owner yields full information out of
products the engine already declares safe. A played game -- solo or match --
never reaches it, and `revealed_board`'s guard is untouched.

The opponent's setup source is reported; the arrangement it produced never
leaves the server until the game ends.

`views.observer_payload(state, observer)` is the one function that turns a
position into what somebody may see, and *who is asking* is an argument to it.
That is what keeps a solo game and a two-player match from growing two
different opinions about the boundary: one player and two players run the same
code, twice, with a different observer.

## Watching two AIs

**Watch** plays two AIs against each other and shows you the game. Pick a side for each -- a training snapshot, the
trained checkpoint, Phase 12 search, or anything on the evaluation ladder -- and
both armies are dealt by the same sampler a solo game uses.

Both sides are face up, because concealment protects a player and there is no
player here. The transport steps one ply or plays in bursts at three speeds; the
moves-since-combat meter is the thing to watch for a draw creeping up, which is
how a lot of these games end.

Playback is pull, not push. Each burst is one request that advances the game by a
bounded number of moves, for half a second at most, and returns the position, so closing the tab stops the
game instead of leaving a server thread playing to a finish nobody will read.
Both sides are asked for their moves by `opponents.OpponentSeat`, the same
class that answers you, and each keeps its own board with the notes it was
trained on.

A pairing of one policy against itself is refused: from a fixed position two
identical greedy policies play one predetermined game, and its result is an
artifact rather than evidence.

## Two players on one network

`./run.sh --lan` binds `0.0.0.0` and prints the addresses another device can
reach. Both players use the same server: one opens a match, the other joins it
from their own browser, and each arranges their own forty pieces without ever
being shown the other's.

```
./run.sh --lan

  serving  http://127.0.0.1:8000/
  network  open one of these on the other player's device:
             http://192.168.1.24:8000/
```

The flow is a lobby, a code, and two seats:

1. **Open a match.** Choose a name, a colour and the rules. The server returns
   a six-character code from an alphabet with no `I`/`1` or `O`/`0` in it,
   because that code gets read across a room.
2. **The other player joins**, by code or by picking the match out of the list
   on this server. They are told which colour is left before they arrange
   anything - a setup belongs to the side that plays it.
3. **Both arrange and send.** The game deals itself the moment the second
   arrangement arrives.

### Seats, and what a seat may see

Claiming a seat mints a bearer token. Every read and every move presents it in
the `X-Match-Token` header - not the query string, because the access log
echoes the request line - and the token is what tells the payload builder which
observer is asking. There is no code path that serialises a position without a
seat, so "one player, one view" is a property of the shape of the API rather
than of remembering to check it:

| Question | Answered for |
| --- | --- |
| What is on the board? | `public_board_view(state, this seat)` |
| What happened? | `filter_events_for_observer(events, this seat)` |
| Where may I move? | `legal_actions`, and only while this seat is acting |

The other player appears in your payload as a name, whether they have sent
their arrangement, and whether they are still connected. Their forty pieces are
not in it.

### Waiting for the other player

A client watching for the opponent's move holds one request open
(`GET /api/matches/<code>?since=N`) and the server answers it the moment the
position changes, or after 25 seconds, whichever comes first. Moves land
immediately without either browser polling in a loop.

The client gives up on a request still unanswered 40 seconds later and asks
again: by then it is sitting on a connection the network quietly dropped - a
phone that hopped to cellular and back - and a browser can hold one of those
open for minutes before noticing on its own. A tab coming back to the
foreground, or the network coming back, restarts the poll straight away for
the same reason.

### Takeback needs both players

In a solo game **Take back** is a command. In a match it is a request, and the
button says so: the move being unplayed is on a board the other person has
already seen and answered against, so only they can agree to erase it. A player
may ask back their own last ply, and only while it is still the last ply; the
opponent gets **Allow it** / **Decline**, and either answer is final for that
request.

### Disconnections

A reload, a locked phone or a closed lid costs nothing - the seat lives in
`sessionStorage` and the page sits straight back down in it. (Session storage,
not local, and the distinction is load-bearing: a seat belongs to one *tab*, so
two windows on one computer are two players rather than two views of one.)

If a browser stops answering for a seat entirely - a discarded tab takes its
token with it - the position is still on the board waiting for that player. So
after 90 seconds of silence the lobby offers that seat to whoever asks: same
arrangement, same position, new token, and the old token stops working. It is
offered only while somebody is still sitting on the *other* side, since a match
both players walked away from is not one anybody can rejoin.

Leaving does not decide the game. The engine is the only thing that says who
won, so the other player is told the seat is empty and the position is left
exactly as it stands.

On the server, a phone that locks its screen resets its connection and one
that drops off the wi-fi leaves the kernel with no route to it. Both end the
thread that was waiting for that phone's next request, and both are logged as
one line - `192.168.1.24   connection dropped (No route to host)` - rather
than the traceback the standard library prints. A kept-alive connection nobody
has used for two minutes is closed quietly for the same reason. `./run.sh
--lan` on a Mac also runs the server under `caffeinate -i`, so the host does
not idle-sleep out from under the game.

### What this is not

There is no authentication of a person. A seat needs its token, but anyone who
can open the page can take a *free* seat, take over an abandoned one, or start
a solo game. That is the intended trust model for a game on a home network, and
it is why the loopback default is opt-out rather than opt-in. Do not put this
on a network you do not control.

## The older opponents

### The current version (Phase 15 look-ahead)

The Phase 15 working player: the selected Phase 14 move model for policy,
value, rollouts and the direct fallback, and the selected Phase 15 belief
specialist for hidden-rank marginals and hidden-world sampling. Three rungs are
offered - the selected preset under its measured move cap, the same system at
the maximum-strength preset, and the move model on its own with no search.
Search that times out or fails falls back to the direct move. The oracle is not
a selectable mode and the frozen candidate records
`oracle_available_in_production: false`.

Everything it reads lives in the isolated drop at `gpt_agent/search_items_test/`
- the `belief` and `search` packages, the Phase 9/10/11/14 support modules, both
checkpoints and `phase15_search_candidate_v1.json` - and stays there. Nothing is
copied into `stratego/`, `checkpoints/`, `reports/` or `scripts/`, and nothing is
opened for writing. Set `STRATEGO_PHASE15_ROOT` to point at a different drop.

The dropped packages only resolve under their `stratego.*` names, so
`webapp2/phase15.py` appends the drop to `stratego.__path__`,
`stratego.evaluation.__path__` and `stratego.training.__path__` at import time.
That is a runtime `list.append`, not a filesystem change. The repository's own
directories stay *first* on every one of those paths, so a module that already
exists in `stratego/` keeps winning and no other opponent changes behaviour;
only names the repository does not have are answered by the drop. Because
`stratego.engine`, `stratego.model` and `stratego.setups` are never shadowed,
the search sees the same `GameState` class the session builds.

The drop carries no Agent 1 handoff and no P18/B18 checkpoints, so the sanctioned
`load_player_from_candidate` entry point cannot run here: it reads its paths from
the handoff and loads all four models. Instead a minimal handoff is derived from
the frozen candidate, naming only the selected pairing, and passed to the
accepted loaders unchanged - so every digest check is still their own code, and
every digest value still comes from the frozen record. Only the two file
locations are supplied locally. Drop in the real handoff plus P18/B18 and this
collapses back to one `load_player_from_candidate` call.

The candidate's time caps were measured in one process with one torch thread, so
this opponent runs on CPU with one thread by default; `STRATEGO_PHASE15_DEVICE`
overrides it.

When the drop is missing or incomplete the three ids are simply not published,
the server prints `phase15  not available (<reason>)` at startup, and every other
opponent is unaffected.

### Phase 12 look-ahead

Needs a handoff file that isn't on this computer at the moment, so it is
currently left out of the menu. The working search player from Agent 5: accepted Phase 9 C1 for policy/value,
Agent 1C for beliefs, and a named search preset (`tiny`, `small`, `medium`).
`tiny` is the production default (8 worlds, depth 4, 0.5 s cap); `medium` is
the current maximum-strength candidate (slower). Search that times out or
fails falls back to greedy C1. The oracle cannot be selected.

Agent 1C weights live as a **byte-copy** at
`webapp2/models/agent01_1c_final_block_plus_mlp.pt`. The original under
`gpt_agent/checkpoints/phase11b/` is never written. The player is assembled
here rather than through `load_search_player`, which would export into
`gpt_agent/checkpoints/phase12/`.

Search needs the live engine state (sampled worlds stay on the server), so
this opponent does not go through the Phase 4 `PolicyInput` path. Nothing
about those worlds is serialised to the browser.

### Phase 9

The weights live as a **byte-copy** at `webapp2/models/selfplay_c1_v1.pt`
(SHA-256 `dfd698e5b6cf536a523bdd35dd3a32a513c2d83fb7c3936524d59786179b10ea`).
The original `gpt_agent/checkpoints/phase9/selfplay_c1_v1.pt` is never written.
The copy is loaded through the accepted greedy evaluation adapter, the same
decision path Phase 10/11 use.

If the copy is missing and the original is still in `gpt_agent/`, the server
seeds a fresh copy on first use. Torch is required for this opponent; the
Phase 4 ladder still runs without it.

### Phase 14 snapshots

Any `*.pt` in `webapp2/models/training_weights/` becomes a selectable opponent,
after a restart. For anything new use `ai_versions/` instead, which needs no
restart and keeps a score.

These are plain `stratego.model.checkpoint` payloads, not the nested Phase 9
trainer container, so they load through `validate_checkpoint_payload` and the
architecture registry and are decided by the same accepted greedy adapter
(`NeuralCheckpointPolicy`) that Phase 10/11 evaluation uses. Unlike the Phase 9
byte-copy there is no pinned digest -- these are working files that change
between runs -- but the digest of the bytes that played is recorded in the
policy metadata.

They are loaded lazily, on first selection, because there can be any number of
them and most will not be played. The picker's hint line reports each
snapshot's architecture, parameter count and save timestamp.

### What these files claim about themselves

The snapshots currently in that directory report `training_step: 0`, carry no
optimizer or EMA state and no training metrics, and their provenance note reads
"Untrained: its weights carry no strategic meaning". That does not match the
weights. Successive snapshots sit 11-13 apart in L2 where independent
initialisations of this architecture would sit ~170 apart, the pairwise
distances are monotonically ordered by hour, and the parameter norm decays
steadily (120.8 -> 115.7) the way it does under weight decay. Played against
each other from an identical position they diverge within one or two replies.

The weights are a trajectory; the metadata block is a stale template, most
likely copied from the Phase 6 untrained-initialisation tooling by whatever
writes these files. `webapp2/training_weights.py` reports the discrepancy in the
opponent's description rather than picking a side: a checkpoint's playing
strength is a fact about the checkpoint, but where it sits in a training run is
a fact about the run, and this package cannot certify that.

## The board

The board is a real CSS 3D scene, not a picture of one. A single tilted plane
carries the terrain and the 10x10 grid; every piece stands upright on it by
hinging 90 degrees out of that plane, and **an opponent's piece is turned to
face away from you** - the same reason you cannot read one across a real table.

Drag anywhere on the board to turn it: up to 45 degrees of yaw either way and a
camera elevation from steeply overhead to nearly seated. **Reset view** returns
to the default and **Flat view** drops to a plan view, which lays every piece
face-up on its square for players who would rather not fight the perspective.

The default camera is not arbitrary. A card of height `H` cells standing on a
table tilted by `pitch` projects to `H*sin(pitch)` on screen while one rank of
the board projects to `cos(pitch)`, so ranks stay fully legible exactly while
`H <= cot(pitch)`. The defaults - 46 degrees and 0.95 cells, hinged on the near
edge of the square so a piece covers only itself - sit just inside that bound.
Tilt further and pieces start to overlap, which is authentic and is your call.

Artwork is generated geometry in `static/art.js`: twelve original rank emblems,
the field with its river and two lakes, and the regimental back an opponent's
piece shows you. Nothing is fetched, so a hidden piece cannot be drawn from
data the client was never given.

## What the page gives you

- **Setup** from the Phase 7 library sampler, the Phase 4 evaluation bank,
  uniform random, or built by hand with auto-fill and mirror.
- **Play as either colour.** Your own side is always at the near edge; blue's
  view is the same 180-degree rotation the engine normalizes observations into.
- **Fog of war** with stable piece identifiers, so you can track a specific
  unknown piece across the board the way you could over a real board.
- **Rank numbers** are the engine's combat rank, ascending: Spy 1 through
  Marshal 10, so a bigger number always beats a smaller one. (`PIECE_TYPE_CODES`
  in the engine is the *serialisation* alphabet and runs the other way; it is
  deliberately kept out of the interface.)
- **Gold rim** on an opponent piece whose type you have learned; **gold dot**
  on one of your pieces whose type the opponent has learned.
- **Intel panel** listing what is still unaccounted for on the opponent's side -
  the same public deduction the rule-based policies reason with.
- **Move log** of the public event stream: moves, combats, identity reveals and,
  optionally, the derived behavioural events the observation encoder uses.
- **Takeback** that rewinds your move and the opponent's reply together.
- **Draw-pressure meter** for the no-combat move limit.
- **Post-game review** that turns every remaining piece face up.
- **Two players on one network**, each on their own device, each seeing only
  their own side.

## Good to know

- Only this computer can reach the game unless you start it with `--lan`. Then anyone on the network can. Use it on a network you control.
- A game in progress lives in memory. Reloading the page is fine, but closing the server drops it. Finished games are on disk.
- There's no resign button. The engine decides when a game is over.
