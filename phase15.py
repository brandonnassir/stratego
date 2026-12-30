"""Phase 15 belief-guided search opponent, served out of an isolated drop.

Everything Phase 15 needs -- the `belief` package, the `search` package, the
Phase 9/10/11/14 support modules, both checkpoints and the frozen candidate --
lives under `search_items_test/` and stays there. Nothing is copied into
`stratego/`, `checkpoints/`, `reports/` or `scripts/`, and nothing in this
module opens a file inside them for writing.

Binding the drop without moving it
----------------------------------
The dropped packages use `...`-relative imports, so they only resolve as
`stratego.belief`, `stratego.search`, `stratego.training.phase9_behavior` and
so on. Rather than copy them into the package to make those names real, this
module extends the *existing* packages' search paths at import time:

```text
stratego.__path__            += search_items_test/             -> belief/, search/
stratego.evaluation.__path__ += search_items_test/evaluation/  -> phase10_*, phase11_*
stratego.training.__path__   += search_items_test/training/    -> phase9_*, phase10_*, ...
```

This is a runtime-only, in-memory change: `list.append` on a package's
`__path__`, no filesystem write anywhere. The repository's own directories come
*first* on every one of those paths, so a module that already exists in
`stratego/` keeps winning and no existing opponent changes behaviour. Only the
names the repository genuinely does not have are answered by the drop. Because
`stratego.engine`, `stratego.model` and `stratego.setups` are never shadowed,
the search sees the same `GameState` class the webapp's session builds -- there
is no second copy of the engine and no cross-package identity mismatch.

Why the loader is assembled here
--------------------------------
The sanctioned entry point is
`stratego.search.phase15.candidate.load_player_from_candidate`, which reads its
model paths and digests out of the Agent 1 handoff
(`phase15_search_handoff_v1`) and loads all four models -- P18, P24, B18, B24.
The drop carries neither the handoff nor the P18/B18 checkpoints, so that entry
point cannot run here.

What this module does instead is the smallest possible substitution: it derives
a minimal handoff *from the frozen candidate record*, naming only the pairing
the candidate actually selected, and hands it to the accepted loaders
(`loaders.load_move_model`, `loaders.load_belief_specialist`) unchanged. Every
digest check is still the accepted loader's own code, and every digest value
still comes from the frozen record -- the checkpoint sha256, the model-state
digest, the belief state digest, the bound backbone and the applied
temperature. The only thing supplied locally is where the two files sit, which
is the one fact the missing handoff would otherwise have carried. A checkpoint
that is not the one the candidate froze is refused exactly as before.

Drop in the real handoff plus the P18/B18 checkpoints and this can be replaced
by a single `load_player_from_candidate` call; nothing else here would change.

Three rungs are published, all from the one loaded player:

``phase15_search_selected``   the frozen selection at the selected preset,
                              under the candidate's measured move cap
``phase15_search_maximum``    the same system at the maximum-strength preset
``phase15_p24_direct``        the move model alone, no search: the move the
                              search falls back to, offered as the fast rung

The oracle is not reachable. It is not a mode of the working player, the
candidate records ``oracle_available_in_production: false``, and this module
publishes only the three ids above.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .neural import GPT_AGENT_ROOT

#: Where the isolated drop lives. Everything Phase 15 reads is under here.
DROP_ENV_VAR = "STRATEGO_PHASE15_ROOT"
DEFAULT_DROP_ROOT = GPT_AGENT_ROOT / "search_items_test"

#: The frozen candidate, inside the drop.
CANDIDATE_FILENAME = "phase15_search_candidate_v1.json"

#: Used on a computer without that folder. `get_models.py` puts the models here;
#: the code itself is already in this game's own copy of the engine.
BUNDLED_ROOT = Path(__file__).resolve().parent / "models" / "current_version"

#: Public opponent ids. The mode names are the working player's own.
MODE_SELECTED = "selected_search"
MODE_MAX_STRENGTH = "maximum_strength"
MODE_DIRECT = "p24_direct"
PHASE15_MODES = (MODE_SELECTED, MODE_MAX_STRENGTH, MODE_DIRECT)
DEFAULT_MODE = MODE_SELECTED

POLICY_IDS = {
    MODE_SELECTED: "phase15_search_selected",
    MODE_MAX_STRENGTH: "phase15_search_maximum",
    MODE_DIRECT: "phase15_p24_direct",
}
POLICY_ID_TO_MODE = {policy_id: mode for mode, policy_id in POLICY_IDS.items()}
DEFAULT_POLICY_ID = POLICY_IDS[DEFAULT_MODE]

#: The candidate's time caps were measured in one process with one torch thread,
#: so that is what this opponent reproduces by default. A cap is enforced either
#: way -- a slower device does not play worse moves, it falls back more often --
#: but matching the measurement conditions keeps the published cap meaningful.
#: Set this to ``mps`` or ``cuda`` to override.
DEVICE_ENV_VAR = "STRATEGO_PHASE15_DEVICE"

_LOCK = threading.RLock()
_INFER_LOCK = threading.Lock()
_PLAYER = None
_RECORD: dict | None = None
_LOADED_DEVICE: str | None = None
_AVAILABLE: bool | None = None
_BOUND = False


class Phase15OpponentError(RuntimeError):
    """The Phase 15 search player cannot be used as a browser opponent."""


def drop_root() -> Path:
    chosen = os.environ.get(DROP_ENV_VAR)
    if chosen:
        return Path(chosen)
    if (DEFAULT_DROP_ROOT / CANDIDATE_FILENAME).is_file():
        return DEFAULT_DROP_ROOT
    return BUNDLED_ROOT


def candidate_path() -> Path:
    return drop_root() / CANDIDATE_FILENAME


# ---------------------------------------------------------------------------
# Binding the drop
# ---------------------------------------------------------------------------


def bind_drop() -> Path:
    """Make the dropped packages importable under their `stratego.*` names.

    Appends, never prepends: the repository's own modules keep priority, so
    this can only add names that do not already exist. Idempotent, and it
    writes nothing to disk.
    """
    global _BOUND
    root = drop_root()
    if not root.is_dir():
        raise Phase15OpponentError(f"no Phase 15 drop at {root}")

    import stratego
    import stratego.evaluation
    import stratego.training

    for package, directory in (
        (stratego, root),
        (stratego.evaluation, root / "evaluation"),
        (stratego.training, root / "training"),
    ):
        entry = str(directory)
        if directory.is_dir() and entry not in package.__path__:
            package.__path__.append(entry)
    _BOUND = True
    return root


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def _read_candidate() -> dict:
    """The frozen candidate, without loading a single tensor."""
    path = candidate_path()
    if not path.is_file():
        raise Phase15OpponentError(f"no Phase 15 candidate at {path}")
    record = json.loads(path.read_text())
    if record.get("artifact") != "phase15_search_candidate_v1":
        raise Phase15OpponentError(
            f"{path} is not a phase15_search_candidate_v1 document"
        )
    if record.get("oracle_available_in_production") is not False:
        raise Phase15OpponentError(
            f"{path} does not record oracle_available_in_production = false"
        )
    return record


def _checkpoint_paths(record: dict) -> "tuple[Path, Path]":
    """The two files the candidate names, located inside the drop.

    The record carries absolute paths from the machine that froze it, so only
    the basenames are meaningful here; the digests are what bind the bytes.
    """
    root = drop_root()
    move = root / Path(record["move_model"]["checkpoint_path"]).name
    belief = root / Path(record["belief_model"]["checkpoint_path"]).name
    return move, belief


def unavailable_reason() -> str | None:
    """Why this opponent cannot be offered, or ``None`` when it can be.

    Cheap: it reads one JSON file, stats two more and imports the loader. No
    checkpoint is opened, so this is safe to call while building ``/api/meta``.
    """
    try:
        record = _read_candidate()
    except Exception as error:
        return str(error)
    for path in _checkpoint_paths(record):
        if not path.is_file():
            return f"the candidate names {path.name}, which is not in {drop_root()}"
    try:
        bind_drop()
        import stratego.search.phase15.candidate  # noqa: F401
    except Exception as error:
        return f"the Phase 15 drop is not importable: {error}"
    return None


def available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is None:
        _AVAILABLE = unavailable_reason() is None
    return _AVAILABLE


def is_phase15_policy_id(policy_id: str) -> bool:
    return policy_id in POLICY_ID_TO_MODE


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    return os.environ.get(DEVICE_ENV_VAR) or "cpu"


def _derived_handoff(record: dict, move_model: str, provider: str) -> dict:
    """A minimal `phase15_search_handoff_v1`, built from the frozen candidate.

    Only the selected pairing is named. Every digest is copied out of the
    record, so the accepted loaders make exactly the checks they would have
    made against the real handoff; only the two paths are local.
    """
    move = record["move_model"]
    belief = record["belief_model"]
    calibration = record["belief_calibration"]
    move_path, belief_path = _checkpoint_paths(record)
    return {
        "artifact": "phase15_search_handoff_v1",
        "derived_from": "phase15_search_candidate_v1",
        "policy_models": {
            move_model: {
                "logical_identity": move["logical_identity"],
                "checkpoint_path": move_path.name,
                "checkpoint_sha256": move["checkpoint_sha256"],
                "model_state_digest": move["model_state_digest"],
                "global_optimizer_step": move["global_optimizer_step"],
                "phase14_candidate_hour": move["phase14_candidate_hour"],
                "phase14_archive_sha256": move["phase14_archive_sha256"],
            }
        },
        "belief_models": {
            provider: {
                "checkpoint_path": belief_path.name,
                "checkpoint_sha256": belief["checkpoint_sha256"],
                "state_digest": belief["state_digest"],
                "bound_policy": belief["prefix_backbone"],
                "calibration": {
                    "applied_temperature": calibration["applied_temperature"],
                    "fitted_temperature": calibration["fitted_temperature"],
                    "keep_calibrated": calibration["keep_calibrated"],
                },
            }
        },
        "corpus": dict(record["evidence"].get("corpus") or {}),
    }


def _mode_description(mode: str, record: dict) -> str:
    """Written from the frozen record, so it cannot drift from what is loaded."""
    selection = record["selected_system"]
    move_model = selection["move_model"]
    if mode == MODE_DIRECT:
        return (
            f"Phase 15 {move_model} direct: the frozen Phase 14 move model played "
            "greedily, with no search and no beliefs. This is the move the search "
            "falls back to, offered on its own as the fast rung."
        )
    if mode == MODE_SELECTED:
        block = record["search"]
        preset = block["selected_preset"]
        note = "The frozen selection."
    else:
        block = record["maximum_strength"]
        preset = block["preset_id"]
        note = "Maximum-strength preset; slower per move."
    cap = (record.get("time_caps_seconds") or {}).get(mode)
    cap_text = f", {cap}s move cap" if cap is not None else ""
    return (
        f"Phase 15 belief-guided search ({preset}): {move_model} moves + "
        f"{selection['belief_model']} beliefs, {block['worlds']} worlds, "
        f"{block['root_candidates']} candidates, depth {block['rollout_depth']}"
        f"{cap_text}. Falls back to the direct {move_model} move on timeout or "
        f"search error. {note}"
    )


def _load_player():
    """Build the frozen player from the drop. Read-only, outside the repository."""
    import torch

    root = bind_drop()

    from stratego.search.phase15.candidate import load_candidate
    from stratego.search.phase15.contract import pairing as pairing_of
    from stratego.search.phase15.loaders import (
        Phase15Models,
        load_belief_specialist,
        load_move_model,
    )
    from stratego.search.phase15.player import Phase15SearchPlayer
    from stratego.search.phase15.systems import build_engine

    device = _pick_device()
    if device == "cpu":
        torch.set_num_threads(1)

    record = load_candidate(candidate_path())
    pairing_id = record["selected_system"]["pairing_id"]
    target = pairing_of(pairing_id)
    # Only the selected pairing's move model is loaded, so the direct rung has
    # to be that same model. A candidate that selected the other one would need
    # a different public id, so say so here rather than fail at the first move.
    if MODE_DIRECT != f"{target.move_model}_direct":
        raise Phase15OpponentError(
            f"{candidate_path()} selects {target.move_model}, but the direct rung "
            f"published here is {MODE_DIRECT!r}; update POLICY_IDS to match"
        )
    handoff = _derived_handoff(record, target.move_model, target.provider)

    move = load_move_model(target.move_model, handoff, root=root, device=device)
    belief = load_belief_specialist(
        target.provider, handoff, {target.move_model: move}, root=root, device=device
    )
    models = Phase15Models(
        handoff=handoff,
        handoff_path=f"<derived from {candidate_path()}>",
        move_models={target.move_model: move},
        specialists={target.provider: belief},
    )
    systems = {
        MODE_SELECTED: build_engine(
            pairing_id, models, record["search"]["selected_preset"], device=device
        ),
        MODE_MAX_STRENGTH: build_engine(
            pairing_id, models, record["maximum_strength"]["preset_id"], device=device
        ),
    }
    player = Phase15SearchPlayer(
        systems,
        models,
        mode=DEFAULT_MODE,
        time_caps=dict(record["time_caps_seconds"]),
        device=device,
    )
    _remember_scores(systems[MODE_SELECTED].engine)
    global _LOADED_DEVICE, _RECORD
    _LOADED_DEVICE = device
    _RECORD = record
    return player


#: The look-ahead's last answer, with a score for each move it considered. The
#: player only passes on the move itself. Read and written under `_INFER_LOCK`.
_LAST: "dict[str, object]" = {"decision": None}


def _remember_scores(engine) -> None:
    """Keep each full answer in `_LAST` on its way through. Changes nothing else."""
    choose = engine.choose_action

    def choose_and_remember(*args, **kwargs):
        decision = choose(*args, **kwargs)
        _LAST["decision"] = decision
        return decision

    engine.choose_action = choose_and_remember


def get_search_player():
    """Process-wide loaded player. The first call pays for both checkpoints."""
    global _PLAYER
    with _LOCK:
        if _PLAYER is None:
            try:
                _PLAYER = _load_player()
            except Phase15OpponentError:
                raise
            except Exception as error:
                raise Phase15OpponentError(
                    f"failed to load the Phase 15 search player: {error}"
                ) from error
        return _PLAYER


def preload() -> dict:
    """Load now so the first human game is not paused on two checkpoints."""
    player = get_search_player()
    from stratego.search.phase15.player import PLAYER_VERSION

    record = _RECORD or {}
    return {
        "player_version": PLAYER_VERSION,
        "integration_version": record.get("integration_version"),
        "pairing_id": record["selected_system"]["pairing_id"],
        "selected_preset": record["search"]["selected_preset"],
        "default_mode": DEFAULT_MODE,
        "device": _LOADED_DEVICE,
        "drop_root": str(drop_root()),
        "modes": list(PHASE15_MODES),
        "oracle_available_in_production": player.describe()[
            "oracle_available_in_production"
        ],
    }


# ---------------------------------------------------------------------------
# Session-facing opponent
# ---------------------------------------------------------------------------


class Phase15WebOpponent:
    """One named Phase 15 mode, sharing the process-wide player.

    Duck-typed for ``session.decide_action``. Search needs the live state so it
    can sample hidden worlds, so this exposes ``decide_on_state`` rather than
    the observer-safe ``Policy.decide`` path.
    """

    stochastic = False

    def __init__(self, mode: str) -> None:
        if mode not in PHASE15_MODES:
            raise Phase15OpponentError(
                f"unknown Phase 15 mode {mode!r}; expected one of {PHASE15_MODES}"
            )
        from stratego.search.phase15.player import PLAYER_VERSION

        self.mode = mode
        self.policy_id = POLICY_IDS[mode]
        self.policy_version = f"{PLAYER_VERSION}+{mode}"
        self.description = _mode_description(mode, _RECORD or _read_candidate())

    def decide_on_state(self, state) -> int:
        return self.choose_on_state(state)["action"]

    def choose_on_state(self, state, *, varied_moves: float = 0.0,
                        varied_within: "float | None" = None) -> dict:
        """The move, plus whether the look-ahead finished (`opponents.py` counts it).

        With `varied_moves` it may pick another move the look-ahead rated about
        as high. When the look-ahead didn't finish there are no ratings, so the
        fallback move is played as it is.
        """
        player = get_search_player()
        with _INFER_LOCK:
            _LAST["decision"] = None
            decision = player.decide(state, mode=self.mode)
            rated = _LAST["decision"]
        favorite = action = int(decision.action_id)
        if varied_moves > 0 and decision.searched and rated is not None:
            from .ai_player import pick_varied

            action = pick_varied(
                state,
                [int(option.absolute_action_id) for option in rated.candidates],
                [float(option.score) for option in rated.candidates],
                favorite=favorite, amount=varied_moves, within=varied_within,
            )
        return {
            "action": action,
            "favorite": favorite,
            "seconds": round(float(decision.seconds), 4),
            "looked_ahead": bool(decision.searched),
            "problem": decision.fallback_reason,
        }


def build_phase15_policy(policy_id: str) -> Phase15WebOpponent:
    mode = POLICY_ID_TO_MODE.get(policy_id)
    if mode is None:
        raise Phase15OpponentError(f"unknown Phase 15 opponent {policy_id!r}")
    get_search_player()
    return Phase15WebOpponent(mode)


def phase15_catalog_entries() -> list[dict]:
    """Describe the Phase 15 opponents for ``/api/meta`` without loading models."""
    if not available():
        return []
    try:
        from stratego.search.phase15.player import PLAYER_VERSION

        record = _RECORD or _read_candidate()
        # The frozen selection first, then maximum strength, then the direct rung.
        order = (MODE_SELECTED, MODE_MAX_STRENGTH, MODE_DIRECT)
        return [
            {
                "policy_id": POLICY_IDS[mode],
                "policy_version": f"{PLAYER_VERSION}+{mode}",
                "description": _mode_description(mode, record),
                "stochastic": False,
                "tier": "search",
            }
            for mode in order
        ]
    except Exception:
        return []


def preferred_policy_id() -> str | None:
    """The opponent the setup screen should select when Phase 15 is available."""
    return DEFAULT_POLICY_ID if available() else None
