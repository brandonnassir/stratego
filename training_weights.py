"""Training snapshots from `models/training_weights/`, playable as opponents.

These are ordinary `stratego.model.checkpoint` payloads -- not the nested
Phase 9 trainer container `neural.py` unwraps -- so they go straight through
`validate_checkpoint_payload` and the architecture registry, and are decided by
the same accepted greedy adapter (`NeuralCheckpointPolicy`) that Phase 10/11
evaluation uses. Nothing here is a webapp-only imitation of the network.

Discovery is by directory listing, not a hardcoded roster. Snapshots arrive on
a schedule, so dropping `hour_030.pt` into the directory makes it selectable on
the next restart without touching this file.

A note on what these files claim about themselves
-------------------------------------------------
Every snapshot in this directory reports `training_step: 0`, carries no
optimizer or EMA state, no training metrics, and a provenance note reading
"Untrained: its weights carry no strategic meaning". That metadata is not
consistent with the weights: successive snapshots sit 11-13 apart in L2 while
independent initialisations of this architecture would sit ~170 apart, the
pairwise distances are monotonically ordered by hour, and the parameter norm
decays steadily (120.8 -> 115.7) the way it does under weight decay. The
weights are a trajectory; the metadata block is a stale template.

So this module reports both and asserts neither. `describe` surfaces the
checkpoint's own `training_step` and provenance note alongside the file's
timestamp, and the catalogue label is the filename -- which is the only claim
about these files that is actually load-bearing. A checkpoint's playing
strength is a fact about the checkpoint; where it sits in a training run is a
fact about the run, and this package is not in a position to certify it.
"""

from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path

from stratego.evaluation.policy import Policy

WEBAPP_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = WEBAPP_ROOT / "models" / "training_weights"

#: Policy ids are `training_<stem>`. The stem is restricted so a filename can
#: never smuggle a path separator or a route-breaking character into an id that
#: ends up in a URL and a JSON document.
_SAFE_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,48}$")

POLICY_PREFIX = "training_"
POLICY_VERSION_SUFFIX = "+greedy+float32"

_LOCK = threading.RLock()
_POLICIES: dict[str, Policy] = {}
_MANIFEST: list[dict] | None = None


class TrainingWeightsError(RuntimeError):
    """A snapshot in `models/training_weights/` cannot be used as an opponent."""


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def policy_id_for(path: Path) -> str:
    return f"{POLICY_PREFIX}{path.stem}"


def is_training_policy_id(policy_id: str) -> bool:
    return str(policy_id).startswith(POLICY_PREFIX)


def _checkpoint_files() -> list[Path]:
    """Snapshots on disk, in filename order.

    `hour_006` before `hour_024` because the names are zero-padded, which is
    what makes a plain sort the chronological one.
    """
    if not WEIGHTS_DIR.is_dir():
        return []
    return sorted(
        path
        for path in WEIGHTS_DIR.glob("*.pt")
        if path.is_file() and _SAFE_STEM.match(path.stem)
    )


def path_for(policy_id: str) -> Path:
    stem = str(policy_id)[len(POLICY_PREFIX):]
    if not _SAFE_STEM.match(stem):
        raise TrainingWeightsError(f"unusable snapshot name {stem!r}")
    # Resolved and re-checked against the directory rather than trusting the
    # id: this string arrives from an HTTP request.
    candidate = (WEIGHTS_DIR / f"{stem}.pt").resolve()
    if candidate.parent != WEIGHTS_DIR.resolve() or not candidate.is_file():
        raise TrainingWeightsError(
            f"no training snapshot named {stem!r} in {WEIGHTS_DIR}"
        )
    return candidate


def _file_digest(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Description, without loading torch
# ---------------------------------------------------------------------------


def _read_header(path: Path) -> dict:
    """The checkpoint's self-description. Needs torch; returns {} without it."""
    try:
        import torch
    except ImportError:
        return {}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    configuration = payload.get("model_configuration") or {}
    provenance = payload.get("provenance") or {}
    return {
        "architecture": payload.get("model_architecture_id"),
        "candidate_id": configuration.get("candidate_id"),
        "parameter_count": provenance.get("parameter_count"),
        "created": payload.get("creation_timestamp"),
        "training_step": payload.get("training_step"),
        "training_iteration": payload.get("training_iteration"),
        "provenance_note": provenance.get("note"),
        "observation_version": payload.get("observation_version"),
    }


def _describe(path: Path, header: dict) -> str:
    """One line for the opponent picker: what it is, and what it claims."""
    bits = [f"Training snapshot {path.stem}"]
    candidate = header.get("candidate_id")
    architecture = header.get("architecture")
    if candidate or architecture:
        shape = " ".join(part for part in (candidate, architecture) if part)
        count = header.get("parameter_count")
        bits.append(f"({shape}{f', {count:,} params' if count else ''})")
    created = header.get("created")
    if created:
        bits.append(f"saved {created}")
    sentence = " ".join(bits) + ". Greedy over legal policy logits."

    # The discrepancy is reported rather than resolved. A player choosing an
    # opponent is entitled to know the file disagrees with its own filename.
    step = header.get("training_step")
    note = header.get("provenance_note") or ""
    if step == 0 or "ntrained" in note:
        sentence += (
            " Note: this file's own metadata reports training_step 0 and an"
            " 'untrained' provenance note, which does not match weights that"
            " differ from the other snapshots along an ordered trajectory."
            " Trust the filename over the metadata, or neither."
        )
    return sentence


def manifest() -> list[dict]:
    """Catalogue entries for `/api/meta`, one per snapshot on disk.

    Reads each header once and caches, because this is called on every meta
    request and a header read is a full `torch.load`.
    """
    global _MANIFEST
    with _LOCK:
        if _MANIFEST is None:
            entries = []
            for path in _checkpoint_files():
                header = _read_header(path)
                entries.append(
                    {
                        "policy_id": policy_id_for(path),
                        "policy_version": f"{path.stem}{POLICY_VERSION_SUFFIX}",
                        "label": f"Training snapshot {path.stem}",
                        "description": _describe(path, header),
                        "stochastic": False,
                        "tier": "training",
                    }
                )
            _MANIFEST = entries
        return list(_MANIFEST)


def catalog_entries() -> list[dict]:
    return manifest()


def available() -> bool:
    return bool(_checkpoint_files())


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _model_from_checkpoint(path: Path, *, device: str):
    """Rebuild the network through the engine's own checkpoint contract."""
    import torch
    from stratego.model.checkpoint import (
        architecture_registration,
        validate_checkpoint_payload,
    )

    torch.set_num_threads(1)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TrainingWeightsError(f"{path} is not a checkpoint payload")

    # `validate_checkpoint_payload` is the authority on whether this file is a
    # loadable checkpoint; it raises with the specific violated condition.
    metadata = validate_checkpoint_payload(payload, source=str(path))
    registration = architecture_registration(payload["model_architecture_id"])
    config = registration.config_from_dict(payload["model_configuration"])
    model = registration.build(config)
    model.load_state_dict(
        {name: tensor.to(torch.float32) for name, tensor in payload["state_dict"].items()},
        strict=True,
    )
    model = model.to(device=torch.device(device), dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)

    metadata["checkpoint_path"] = str(path)
    # Not pinned to an expected value: unlike the Phase 9 byte-copy these are
    # working files that change between runs. Recorded so a game can be tied
    # back to the exact bytes that played it.
    metadata["checkpoint_file_digest"] = _file_digest(path)
    metadata["loaded_device"] = device
    metadata["loaded_dtype"] = str(torch.float32)
    return model, metadata


def _build_policy(policy_id: str) -> Policy:
    import torch
    from stratego.model.policy_adapter import DECISION_MODE_GREEDY, NeuralCheckpointPolicy

    path = path_for(policy_id)
    device = _pick_device()
    model, metadata = _model_from_checkpoint(path, device=device)

    entry = next((item for item in manifest() if item["policy_id"] == policy_id), None)

    # Read in the class body below. `Policy` takes its identity from class
    # attributes, so each snapshot needs its own subclass.
    snapshot_id = policy_id
    snapshot_version = f"{path.stem}{POLICY_VERSION_SUFFIX}"
    snapshot_description = (
        entry["description"] if entry else f"Training snapshot {path.stem}"
    )

    class TrainingSnapshotPolicy(NeuralCheckpointPolicy):
        policy_id = snapshot_id
        policy_version = snapshot_version
        decision_mode = DECISION_MODE_GREEDY
        stochastic = False
        description = snapshot_description

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._infer_lock = threading.Lock()

        def decide(self, request):
            # One inference at a time: a single model is shared by every game
            # on this server, and the adapter is not reentrant.
            with self._infer_lock:
                return super().decide(request)

    return TrainingSnapshotPolicy(
        model,
        metadata=metadata,
        device=device,
        dtype=torch.float32,
    )


def get_policy(policy_id: str) -> Policy:
    """Process-wide loaded snapshot. First selection pays for the load.

    Deliberately not preloaded at startup: there can be any number of these on
    disk and most of them will not be played, so a boot that loads all of them
    spends its time on the ones nobody chose.
    """
    with _LOCK:
        policy = _POLICIES.get(policy_id)
        if policy is None:
            try:
                policy = _build_policy(policy_id)
            except TrainingWeightsError:
                raise
            except Exception as error:
                raise TrainingWeightsError(
                    f"failed to load training snapshot {policy_id!r}: {error}"
                ) from error
            _POLICIES[policy_id] = policy
        return policy
