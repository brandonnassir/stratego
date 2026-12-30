"""Phase 12 search opponent, assembled from local copies inside this package.

Search is not a Phase 4 ``Policy``: it needs the live ``GameState`` so it can
sample hidden worlds. The session therefore calls ``decide_on_state`` rather
than the observer-safe ``PolicyInput`` path. Decision rules are the frozen
production player (accepted Phase 9 C1 policy/value, Agent 1C beliefs, named
search preset, direct-C1 fallback) — the same stack ``scripts/play_phase12.py``
uses.

``load_search_player`` is deliberately not called. That loader exports a
Phase 9 evaluation copy into ``gpt_agent/checkpoints/phase12/``, and this
package must not write there. C1 is loaded from the webapp Phase 9 byte-copy;
Agent 1C is loaded from a byte-copy under ``webapp/models/``. Digests are
checked against the Phase 11B handoff, read-only.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from .neural import (
    COPY_PATH as PHASE9_COPY_PATH,
    EXPECTED_SHA256 as PHASE9_SHA256,
    GPT_AGENT_ROOT,
    NeuralOpponentError,
    WEBAPP_ROOT,
    ensure_copy as ensure_phase9_copy,
    file_sha256,
)

HANDOFF_PATH = GPT_AGENT_ROOT / "reports" / "phase11b" / "phase12_handoff.json"
AGENT1C_FILENAME = "agent01_1c_final_block_plus_mlp.pt"
AGENT1C_COPY_PATH = WEBAPP_ROOT / "models" / AGENT1C_FILENAME

# Public CLI mode names. Budget numbers are read from the player module, not
# restated here.
MODE_TINY = "tiny"
MODE_SMALL = "small"
MODE_MEDIUM = "medium"
SEARCH_MODES = (MODE_TINY, MODE_SMALL, MODE_MEDIUM)
DEFAULT_MODE = MODE_TINY
MAX_STRENGTH_MODE = MODE_MEDIUM

POLICY_IDS = {
    MODE_TINY: "phase12_search_tiny",
    MODE_SMALL: "phase12_search_small",
    MODE_MEDIUM: "phase12_search_medium",
}
POLICY_ID_TO_MODE = {policy_id: mode for mode, policy_id in POLICY_IDS.items()}
DEFAULT_POLICY_ID = POLICY_IDS[DEFAULT_MODE]

_LOCK = threading.RLock()
_PLAYER = None
_LOADED_DEVICE: str | None = None
_AGENT1C_OK: bool | None = None
_INFER_LOCK = threading.Lock()


class Phase12OpponentError(RuntimeError):
    """The Phase 12 search player cannot be used as a browser opponent."""


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _read_handoff() -> dict:
    if not HANDOFF_PATH.is_file():
        raise Phase12OpponentError(f"Phase 12 handoff is not at {HANDOFF_PATH}")
    handoff = json.loads(HANDOFF_PATH.read_text())
    if handoff.get("artifact") != "phase11b_phase12_handoff_v1":
        raise Phase12OpponentError(f"{HANDOFF_PATH} is not the Phase 12 handoff")
    return handoff


def _agent1c_source(handoff: dict) -> tuple[Path, str]:
    record = handoff["agent1c_checkpoint"]
    source = GPT_AGENT_ROOT / record["path"]
    return source, str(record["sha256"])


def _copy_agent1c(source: Path, expected: str) -> None:
    if not source.is_file():
        raise Phase12OpponentError(
            f"Agent 1C checkpoint is not at {source}; cannot seed the webapp copy"
        )
    digest = file_sha256(source)
    if digest != expected:
        raise Phase12OpponentError(
            f"{source} has SHA-256 {digest}, expected {expected}; "
            "refusing to copy a file that is not the accepted Agent 1C checkpoint"
        )
    AGENT1C_COPY_PATH.parent.mkdir(parents=True, exist_ok=True)
    staging = AGENT1C_COPY_PATH.with_suffix(".pt.staging")
    shutil.copyfile(source, staging)
    staging.replace(AGENT1C_COPY_PATH)


def ensure_agent1c_copy() -> Path:
    """Return the webapp Agent 1C copy, creating it from the original if needed.

    The original under ``gpt_agent/`` is only read. A digest mismatch on an
    existing copy is refused rather than overwritten.
    """
    handoff = _read_handoff()
    source, expected = _agent1c_source(handoff)
    if AGENT1C_COPY_PATH.is_file():
        digest = file_sha256(AGENT1C_COPY_PATH)
        if digest != expected:
            raise Phase12OpponentError(
                f"{AGENT1C_COPY_PATH} has SHA-256 {digest}, expected {expected}; "
                "the webapp copy was altered. Replace it with a fresh byte-copy "
                f"of {source}"
            )
        return AGENT1C_COPY_PATH
    _copy_agent1c(source, expected)
    digest = file_sha256(AGENT1C_COPY_PATH)
    if digest != expected:
        raise Phase12OpponentError(
            f"fresh copy at {AGENT1C_COPY_PATH} has SHA-256 {digest}, expected {expected}"
        )
    return AGENT1C_COPY_PATH


def copy_ready() -> bool:
    """True when the Phase 9 copy and the Agent 1C copy can be used."""
    global _AGENT1C_OK
    if _AGENT1C_OK is True:
        return True
    try:
        ensure_phase9_copy()
        ensure_agent1c_copy()
    except Exception:
        _AGENT1C_OK = False
        return False
    _AGENT1C_OK = True
    return True


def is_phase12_policy_id(policy_id: str) -> bool:
    return policy_id in POLICY_ID_TO_MODE


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _mode_description(mode: str) -> str:
    from stratego.search.phase12.contract import SEARCH_PRESETS
    from stratego.search.phase12.player import MODE_PRESETS, MODE_TIME_CAP_SECONDS

    config = SEARCH_PRESETS[MODE_PRESETS[mode]]
    cap = MODE_TIME_CAP_SECONDS[mode]
    notes = []
    if mode == DEFAULT_MODE:
        notes.append("Production default.")
    if mode == MAX_STRENGTH_MODE:
        notes.append("Current maximum-strength candidate.")
    suffix = (" " + " ".join(notes)) if notes else ""
    return (
        f"Phase 12 search ({config.preset_id}): accepted Phase 9 C1 policy/value "
        f"+ Agent 1C beliefs, {config.worlds} worlds, depth {config.rollout_depth}, "
        f"{cap}s move cap. Falls back to greedy C1 on timeout.{suffix}"
    )


def _load_player():
    """Build the production player from webapp copies. gpt_agent is read-only."""
    from stratego.belief.phase11b.features import belief_head_digest
    from stratego.search.phase12.contract import PROVIDER_AGENT1C
    from stratego.search.phase12.player import Phase12SearchPlayer
    from stratego.search.phase12.providers import build_belief_provider
    from stratego.training.phase9_behavior import state_dict_digest
    from stratego.training.phase9_checkpoint import (
        model_from_payload,
        read_phase9_payload,
        validate_phase9_payload,
    )

    import torch

    torch.set_num_threads(1)

    phase9_path = ensure_phase9_copy()
    agent1c_path = ensure_agent1c_copy()
    handoff = _read_handoff()
    device = _pick_device()

    payload = read_phase9_payload(phase9_path)
    validate_phase9_payload(payload, source=str(phase9_path))
    model = model_from_payload(payload, device=device)
    model.eval()
    model.requires_grad_(False)

    observed_state = state_dict_digest(model)
    observed_head = belief_head_digest(model)
    expected = handoff["accepted_phase9_checkpoint"]
    if observed_state != expected["model_state_digest"]:
        raise Phase12OpponentError(
            f"loaded Phase 9 model_state_digest {observed_state} != "
            f"handoff {expected['model_state_digest']}"
        )
    if observed_head != expected["belief_head_digest"]:
        raise Phase12OpponentError(
            f"loaded Phase 9 belief_head_digest {observed_head} != "
            f"handoff {expected['belief_head_digest']}"
        )
    if expected["sha256"] != PHASE9_SHA256:
        raise Phase12OpponentError(
            f"handoff Phase 9 sha256 {expected['sha256']} != webapp copy {PHASE9_SHA256}"
        )

    record = handoff["agent1c_checkpoint"]
    provider = build_belief_provider(
        PROVIDER_AGENT1C,
        encoder=model,
        agent1c_checkpoint=agent1c_path,
        expected_agent1c_sha256=record["sha256"],
        expected_agent1c_state_digest=record["state_dict_digest"],
        production=True,
        device=device,
    )
    identity = {
        "source_checkpoint": expected["path"],
        "source_sha256": expected["sha256"],
        "webapp_c1_copy": str(phase9_path),
        "webapp_agent1c_copy": str(agent1c_path),
        "model_state_digest": observed_state,
        "belief_head_digest": observed_head,
        "device": device,
        "dtype": "float32",
        "architecture": expected.get("architecture"),
        "candidate_id": "C1",
        "copy_only": True,
    }
    player = Phase12SearchPlayer(
        model,
        provider,
        mode=DEFAULT_MODE,
        device=device,
        model_identity=identity,
    )
    global _LOADED_DEVICE
    _LOADED_DEVICE = device
    return player


def get_search_player():
    """Process-wide loaded player. First call pays for both checkpoints."""
    global _PLAYER
    with _LOCK:
        if _PLAYER is None:
            try:
                _PLAYER = _load_player()
            except (Phase12OpponentError, NeuralOpponentError):
                raise
            except Exception as error:
                raise Phase12OpponentError(
                    f"failed to load the Phase 12 search player: {error}"
                ) from error
        return _PLAYER


def preload() -> dict:
    """Load now so the first human game is not paused on import."""
    from stratego.search.phase12.contract import SEARCH_VERSION
    from stratego.search.phase12.player import PLAYER_VERSION

    player = get_search_player()
    return {
        "player_version": PLAYER_VERSION,
        "search_version": SEARCH_VERSION,
        "default_mode": DEFAULT_MODE,
        "device": _LOADED_DEVICE,
        "phase9_copy": str(PHASE9_COPY_PATH),
        "agent1c_copy": str(AGENT1C_COPY_PATH),
        "modes": list(SEARCH_MODES),
        "oracle_available_in_production": player.describe()[
            "oracle_available_in_production"
        ],
    }


# ---------------------------------------------------------------------------
# Session-facing opponent
# ---------------------------------------------------------------------------


class Phase12WebOpponent:
    """One named search mode, sharing the process-wide player.

    Duck-typed for ``session.opponent_describe``. Search needs the live
    state, so the session calls ``decide_on_state`` instead of
    ``Policy.decide``.
    """

    stochastic = False

    def __init__(self, mode: str) -> None:
        if mode not in SEARCH_MODES:
            raise Phase12OpponentError(
                f"unknown Phase 12 search mode {mode!r}; expected one of {SEARCH_MODES}"
            )
        self.mode = mode
        self.policy_id = POLICY_IDS[mode]
        from stratego.search.phase12.player import PLAYER_VERSION

        self.policy_version = f"{PLAYER_VERSION}+{mode}"
        self.description = _mode_description(mode)

    def decide_on_state(self, state) -> int:
        player = get_search_player()
        with _INFER_LOCK:
            decision = player.decide(state, mode=self.mode)
        return int(decision.action_id)


def build_phase12_policy(policy_id: str) -> Phase12WebOpponent:
    mode = POLICY_ID_TO_MODE.get(policy_id)
    if mode is None:
        raise Phase12OpponentError(f"unknown Phase 12 opponent {policy_id!r}")
    get_search_player()
    return Phase12WebOpponent(mode)


def phase12_catalog_entries() -> list[dict]:
    """Describe the search opponents for ``/api/meta`` without loading models."""
    if not copy_ready():
        return []
    try:
        from stratego.search.phase12.player import PLAYER_VERSION

        # Production default first, then maximum-strength, then the debug rung.
        order = (MODE_TINY, MODE_MEDIUM, MODE_SMALL)
        return [
            {
                "policy_id": POLICY_IDS[mode],
                "policy_version": f"{PLAYER_VERSION}+{mode}",
                "description": _mode_description(mode),
                "stochastic": False,
                "tier": "search",
            }
            for mode in order
        ]
    except Exception:
        return []


def preferred_policy_id() -> str | None:
    """The opponent the setup screen should select when search is available."""
    return DEFAULT_POLICY_ID if copy_ready() else None
