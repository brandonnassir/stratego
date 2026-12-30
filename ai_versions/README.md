# AI versions

Drop a new AI version into this folder and the game picks it up by itself. No restart, nothing to edit.

You can drop in:

- a `.zip` made on the Mac mini (the easiest)
- a folder
- a single model file (`.pt`)

## What happens next

1. The game waits until the copy is finished.
2. It works out what changed since the last version.
3. It plays a few quick test games, so a broken file shows up here and not in your game.
4. A card appears on the start page with what changed and a **Play it** button.

If something is wrong, the card says what. Fix it in this folder and the game looks again by itself.

## Scores

Every version has its own score, and the score follows the files, not the name. A new model under an old name starts from zero. A renamed version keeps its score.

To remove a version, move it out of this folder. Your saved games against it stay in `my_games`.

A version can contain code, and that code runs on your laptop. Only drop in versions from your own Mac mini.

---

## For whoever makes a version

`for_the_mac_mini/make_version_folder.py` makes all of this for you and tests it. By hand, a folder looks like this. Only the model is required.

```
night_9/
  model.pt         the model (or one .pt file with any name)
  about.json       what it is and how it plays
  code/stratego/   the code it was trained with
  player.py        a completely custom player, see below
```

### about.json

Every setting is optional.

| Setting | What it does | If you leave it out |
|---|---|---|
| `name` | What the game calls it | The file or folder name |
| `made` | The date, like `"2027-01-02"` | The date inside the model file |
| `what_changed` | One sentence or a list of them, in plain words | Only what the game can see for itself |
| `model` | Which `.pt` file plays, if there are several | `model.pt`, or the only `.pt` file |
| `look_ahead` | `"none"`, `"normal"`, `"strong"`, or `{"boards": 8, "moves": 4, "seconds": 2}` | `"normal"` |
| `varied_moves` | `0` always plays its favorite move. `0.05` picks another about 1 time in 6, `0.1` about 1 in 3. The same scale as Phase 16's `tau`, which settled on `0.15` | `0` |
| `varied_within` | With `varied_moves`, only choose among moves rated at most this far below the best. `0.1` rules out clear mistakes | No limit |
| `boards` | Where its army comes from: `"library"`, `"walled_in"`, `"random"`, `"random_walled_in"`, or a `.json` file in the folder | `"library"` |
| `bomb_hint` | `"fixed"` if it was trained after the bomb fix, `"old"` if before | Read from the model's label |
| `games_to_play` | Counted games before its score is settled | `20` |
| `same_model_as` | `"current"` plays the current version's model with other `boards` or `varied_moves` | |

A `.json` file of boards is a list of armies. Each army is 40 piece numbers from the engine, back row first.

### The bomb fix

A model has to read the same kind of notes it was trained on (`bomb_fix.py` explains why). The game goes by the label in the model file:

- `observation_v2_1_127ch`: trained before the fix.
- `observation_v2_2_127ch`: trained after it. The 127 inputs are the same; only the notes changed.

If a version brings its own code, the game plays a few random moves with that code to see which notes it writes, and refuses a model and code that disagree.

### Its own code

With `code/stratego/` in the folder, the version runs in a separate program that uses only that code. New networks, inputs or look-ahead then work here without changing the game. It still has to load with `stratego.model.checkpoint` and look ahead with `stratego.search.phase12`.

If even that doesn't fit, add a `player.py` with one function:

```python
def load(folder, settings):
    """Return an object with choose(state), which returns a legal action number."""
```

`state` is a game state from the folder's own engine.
