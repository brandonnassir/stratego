"""Phase 9 C1 self-play opponent, served from a byte-copy inside this package.

The original file `gpt_agent/checkpoints/phase9/selfplay_c1_v1.pt` is never
opened for writing. A copy under `webapp/models/` is what the browser game
loads. Decision rules are the accepted evaluation path
(`NeuralCheckpointPolicy`, greedy, float32) — the same adapter Phase 10/11
use — so this is not a webapp-only imitation of the network.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path

from stratego.evaluation.policy import Policy
from stratego.evaluation.registry import build_policy

WEBAPP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WEBAPP_ROOT.parent

# This package is sometimes nested next to a `gpt_agent/` checkout and sometimes
# lives inside that checkout. Prefer the nested layout when present.
_NESTED_GPT_AGENT = REPO_ROOT / "gpt_agent"
GPT_AGENT_ROOT = _NESTED_GPT_AGENT if _NESTED_GPT_AGENT.is_dir() else REPO_ROOT

PHASE9_POLICY_ID = "phase9_selfplay_c1_v1"
PHASE9_POLICY_VERSION = "phase9_checkpoint_v1+greedy+float32"
PHASE9_FILENAME = "selfplay_c1_v1.pt"
EXPECTED_SHA256 = "dfd698e5b6cf536a523bdd35dd3a32a513c2d83fb7c3936524d59786179b10ea"
PHASE9_CONTAINER_VERSION = "phase9_checkpoint_v1"

COPY_PATH = WEBAPP_ROOT / "models" / PHASE9_FILENAME


def _resolve_source_path() -> Path:
    candidates = (
        GPT_AGENT_ROOT / "checkpoints" / "phase9" / PHASE9_FILENAME,
        REPO_ROOT / "checkpoints" / "phase9" / PHASE9_FILENAME,
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


SOURCE_PATH = _resolve_source_path()

PHASE9_DESCRIPTION = (
    "Phase 9 C1 self-play checkpoint, greedy over legal policy logits. "
    "Byte-identical copy of checkpoints/phase9/selfplay_c1_v1.pt; the original "
    "file is not modified."
)

_LOCK = threading.RLock()
_POLICY: Policy | None = None
_LOADED_DEVICE: str | None = None
_COPY_OK: bool | None = None


class NeuralOpponentError(RuntimeError):
    """The Phase 9 copy cannot be used as a browser opponent."""


def file_sha256(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_from_source() -> None:
    """Seed the webapp copy from the original. Read-only on the source."""
    if not SOURCE_PATH.is_file():
        raise NeuralOpponentError(
            f"Phase 9 checkpoint is not at {SOURCE_PATH}; cannot seed the webapp copy"
        )
    source_digest = file_sha256(SOURCE_PATH)
    if source_digest != EXPECTED_SHA256:
        raise NeuralOpponentError(
            f"{SOURCE_PATH} has SHA-256 {source_digest}, expected {EXPECTED_SHA256}; "
            "refusing to copy a file that is not the accepted Phase 9 checkpoint"
        )
    COPY_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Copy to a sibling then replace, so a crashed copy cannot become the
    # playable file.
    staging = COPY_PATH.with_suffix(".pt.staging")
    shutil.copyfile(SOURCE_PATH, staging)
    staging.replace(COPY_PATH)


def ensure_copy() -> Path:
    """Return the webapp copy, creating it from the original if needed.

    The original under `gpt_agent/` is only read. A digest mismatch on an
    existing copy is refused rather than overwritten, so a local file the
    operator put here on purpose cannot be silently replaced.
    """
    if COPY_PATH.is_file():
        digest = file_sha256(COPY_PATH)
        if digest != EXPECTED_SHA256:
            raise NeuralOpponentError(
                f"{COPY_PATH} has SHA-256 {digest}, expected {EXPECTED_SHA256}; "
                "the webapp copy was altered. Replace it with a fresh byte-copy "
                f"of {SOURCE_PATH}"
            )
        return COPY_PATH
    _copy_from_source()
    digest = file_sha256(COPY_PATH)
    if digest != EXPECTED_SHA256:
        raise NeuralOpponentError(
            f"fresh copy at {COPY_PATH} has SHA-256 {digest}, expected {EXPECTED_SHA256}"
        )
    return COPY_PATH


def copy_ready() -> bool:
    global _COPY_OK
    if _COPY_OK is True:
        return True
    try:
        ensure_copy()
    except Exception:
        _COPY_OK = False
        return False
    _COPY_OK = True
    return True


def _pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _model_from_phase9_copy(path: Path, *, device: str):
    """Rebuild C1 from the Phase 9 trainer container's nested model_state.

    The on-disk file is a Phase 9 trainer snapshot. The playable network is the
    standard model checkpoint stored under ``model_state``, loaded through the
    same ``stratego.model.checkpoint`` path Phase 5/6 evaluation already uses.
    """
    import torch
    from stratego.model.checkpoint import (
        architecture_registration,
        validate_checkpoint_payload,
    )

    torch.set_num_threads(1)
    container = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(container, dict):
        raise NeuralOpponentError(
            f"{path} is not a Phase 9 checkpoint container"
        )
    if container.get("phase9_checkpoint_version") != PHASE9_CONTAINER_VERSION:
        raise NeuralOpponentError(
            f"{path} has phase9_checkpoint_version "
            f"{container.get('phase9_checkpoint_version')!r}, expected "
            f"{PHASE9_CONTAINER_VERSION!r}"
        )
    payload = container.get("model_state")
    if not isinstance(payload, dict):
        raise NeuralOpponentError(f"{path} is missing a model_state payload")

    metadata = validate_checkpoint_payload(payload, source=str(path))
    registration = architecture_registration(payload["model_architecture_id"])
    config = registration.config_from_dict(payload["model_configuration"])
    model = registration.build(config)
    model.load_state_dict(
        {
            name: tensor.to(torch.float32)
            for name, tensor in payload["state_dict"].items()
        },
        strict=True,
    )
    model = model.to(device=torch.device(device), dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    metadata["checkpoint_path"] = str(path)
    metadata["checkpoint_file_digest"] = EXPECTED_SHA256
    metadata["loaded_device"] = device
    metadata["loaded_dtype"] = str(torch.float32)
    metadata["phase9_checkpoint_version"] = PHASE9_CONTAINER_VERSION
    return model, metadata


def _load_policy() -> Policy:
    """Build the greedy evaluation policy from the webapp copy."""
    from stratego.model.policy_adapter import DECISION_MODE_GREEDY, NeuralCheckpointPolicy

    import torch

    path = ensure_copy()
    device = _pick_device()
    model, metadata = _model_from_phase9_copy(path, device=device)
    metadata.update(
        {
            "source_path": str(SOURCE_PATH),
            "copy_only": True,
        }
    )

    class Phase9SelfPlayPolicy(NeuralCheckpointPolicy):
        policy_id = PHASE9_POLICY_ID
        policy_version = PHASE9_POLICY_VERSION
        decision_mode = DECISION_MODE_GREEDY
        stochastic = False
        description = PHASE9_DESCRIPTION

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._infer_lock = threading.Lock()

        def decide(self, request):
            with self._infer_lock:
                return super().decide(request)

    policy = Phase9SelfPlayPolicy(
        model,
        metadata=metadata,
        device=device,
        dtype=torch.float32,
    )
    global _LOADED_DEVICE
    _LOADED_DEVICE = device
    return policy


def get_phase9_policy() -> Policy:
    """Process-wide loaded opponent. First call pays for the checkpoint load."""
    global _POLICY
    with _LOCK:
        if _POLICY is None:
            try:
                _POLICY = _load_policy()
            except NeuralOpponentError:
                raise
            except Exception as error:
                raise NeuralOpponentError(
                    f"failed to load the Phase 9 copy as an opponent: {error}"
                ) from error
        return _POLICY


def preload() -> dict:
    """Load the copy now so the first human game is not paused on import."""
    policy = get_phase9_policy()
    return {
        "policy_id": policy.policy_id,
        "policy_version": policy.policy_version,
        "device": _LOADED_DEVICE,
        "checkpoint": str(COPY_PATH),
        "sha256": EXPECTED_SHA256,
    }


def build_opponent_policy(policy_id: str):
    """Resolve a browser opponent by id.

    A version from `ai_versions/`, Phase 15 belief-guided search, Phase 12 search,
    the Phase 9 copy, a training snapshot from `models/training_weights/`, or a
    Phase 4 catalogue policy.
    """
    from . import versions

    if versions.is_version_id(policy_id):
        return versions.FOLDER.player(policy_id)
    if policy_id == PHASE9_POLICY_ID:
        return get_phase9_policy()
    from .phase15 import build_phase15_policy, is_phase15_policy_id

    if is_phase15_policy_id(policy_id):
        return build_phase15_policy(policy_id)
    from .phase12 import build_phase12_policy, is_phase12_policy_id

    if is_phase12_policy_id(policy_id):
        return build_phase12_policy(policy_id)
    from .training_weights import get_policy as get_training_policy
    from .training_weights import is_training_policy_id

    if is_training_policy_id(policy_id):
        return get_training_policy(policy_id)
    return build_policy(policy_id)


def phase9_catalog_entry() -> dict | None:
    """Describe the trained opponent for `/api/meta` without loading weights."""
    if not copy_ready():
        return None
    return {
        "policy_id": PHASE9_POLICY_ID,
        "policy_version": PHASE9_POLICY_VERSION,
        "description": PHASE9_DESCRIPTION,
        "stochastic": False,
        "tier": "trained",
    }
