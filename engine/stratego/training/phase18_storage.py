"""Phase 18: where execution bytes live — the pre-Phase-18 mechanism, restored.

Specification sources:

- `reports/phase18/phase18_execution_storage_policy_v2.md` (adopted 2026-09-09),
  which supersedes v1's "runtime beneath the repository" rule.
- The accepted Phase 8/9/10 precedent this module copies rather than reinvents:
  `synthetic_corpus.default_corpus_root`, `phase9_storage.default_rollout_root`
  and :mod:`stratego.training.phase10_storage`.

Why v1 put the bytes in the wrong place
--------------------------------------
Policy v1 (2026-09-02) directed future execution worktrees to
`output/phase18/worktrees/` and runtime data to `output/phase18/runtime/`, both
inside the repository on the internal disk, and the G3 pilot driver enforced it
by refusing any runtime root outside the canonical tree. Every earlier phase had
done the opposite: a tracked one-line pointer file names a root on the external
volume, an environment variable overrides it per process, and a root naming an
absent `/Volumes/...` mount is `BLOCKED` rather than silently replaced by an
internal path. This module restores that mechanism for Phase 18.

```text
STRATEGO_PHASE18_RUNTIME_ROOT       explicit per-process override
data/phase18_runtime_root.txt       the recorded durable redirect (the external volume)
output/phase18/runtime              the repository default, legacy — a symlink to the
                                    volume since the 2026-09-09 migration
```

The same order resolves the worktree root (`STRATEGO_PHASE18_WORKTREE_ROOT`,
`data/phase18_worktree_root.txt`, `output/phase18/worktrees`).

Placement rule
--------------
Runtime bytes never land inside the tracked tree. :func:`check_runtime_root`
reports `BLOCKED` for a root that resolves inside the repository and for a root
that names an unmounted external volume. A relocated runtime is the same
runtime: a run's identity is its source commit, contract digest and bundle
digests, never the directory its bytes happen to occupy.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

#: The legacy repository default for runtime bytes (policy v1). Since the
#: 2026-09-09 migration this path is a symlink to the external volume, kept so
#: the absolute paths recorded in accepted evidence still resolve.
DEFAULT_PHASE18_RUNTIME_ROOT = "output/phase18/runtime"

#: The legacy repository default for execution worktrees (policy v1); likewise a
#: symlink since the migration.
DEFAULT_PHASE18_WORKTREE_ROOT = "output/phase18/worktrees"

#: Per-process overrides.
PHASE18_RUNTIME_ROOT_ENV = "STRATEGO_PHASE18_RUNTIME_ROOT"
PHASE18_WORKTREE_ROOT_ENV = "STRATEGO_PHASE18_WORKTREE_ROOT"

#: Durable redirects: one-line files holding the roots, exactly as
#: `data/phase9_rollout_root.txt` and `data/phase10_corpus_root.txt` do.
PHASE18_RUNTIME_ROOT_POINTER = "data/phase18_runtime_root.txt"
PHASE18_WORKTREE_ROOT_POINTER = "data/phase18_worktree_root.txt"

#: The one sentence every consumer of this module has to carry forward.
STORAGE_IDENTITY_RULE = (
    "the resolved runtime root is an operational diagnostic recorded in the "
    "launch manifest, never an identity: a Phase 18 run's identity is its source "
    "commit + contract digest + bundle and receipt digests, so the same bytes "
    "copied to another volume are the same run"
)

#: Absolute-path prefix of an external macOS mount. A configured root under
#: this prefix must actually be mounted; see :func:`check_runtime_root`.
EXTERNAL_VOLUME_PREFIX = "/Volumes/"


class Phase18StorageError(RuntimeError):
    """Raised when a Phase 18 storage location is unusable as configured."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_root(environment_variable: str, pointer_relative: str, repository_default: str) -> Path:
    configured = os.environ.get(environment_variable, "").strip()
    if configured:
        return Path(configured).expanduser()
    pointer = repository_root() / pointer_relative
    if pointer.exists():
        recorded = pointer.read_text().strip()
        if recorded:
            return Path(recorded).expanduser()
    return repository_root() / repository_default


def _describe_root(environment_variable: str, pointer_relative: str, repository_default: str) -> dict:
    configured = os.environ.get(environment_variable, "").strip()
    pointer = repository_root() / pointer_relative
    recorded = pointer.read_text().strip() if pointer.exists() else ""
    if configured:
        source = "environment"
    elif recorded:
        source = "pointer_file"
    else:
        source = "repository_default"
    return {
        "root": str(_resolve_root(environment_variable, pointer_relative, repository_default)),
        "source": source,
        "environment_variable": environment_variable,
        "environment_value": configured,
        "pointer_file": str(pointer),
        "pointer_value": recorded,
        "repository_default": str(repository_root() / repository_default),
        "identity_rule": STORAGE_IDENTITY_RULE,
    }


def default_runtime_root() -> Path:
    """Where this installation keeps Phase 18 runtime bytes (receipts, telemetry,
    live stores, bundles). Every driver should ask this rather than assume a
    path, so a relocation is one recorded fact instead of a search-and-replace."""
    return _resolve_root(PHASE18_RUNTIME_ROOT_ENV, PHASE18_RUNTIME_ROOT_POINTER, DEFAULT_PHASE18_RUNTIME_ROOT)


def describe_runtime_root() -> dict:
    """Which redirect (if any) chose the runtime root, for the launch manifest."""
    return _describe_root(PHASE18_RUNTIME_ROOT_ENV, PHASE18_RUNTIME_ROOT_POINTER, DEFAULT_PHASE18_RUNTIME_ROOT)


def default_worktree_root() -> Path:
    """Where new detached execution worktrees are created (`git worktree add`)."""
    return _resolve_root(PHASE18_WORKTREE_ROOT_ENV, PHASE18_WORKTREE_ROOT_POINTER, DEFAULT_PHASE18_WORKTREE_ROOT)


def describe_worktree_root() -> dict:
    return _describe_root(PHASE18_WORKTREE_ROOT_ENV, PHASE18_WORKTREE_ROOT_POINTER, DEFAULT_PHASE18_WORKTREE_ROOT)


def _volume_mount_point(path: Path) -> "Path | None":
    """The `/Volumes/<name>` mount a path sits under, or `None`."""
    text = str(path)
    if not text.startswith(EXTERNAL_VOLUME_PREFIX):
        return None
    remainder = text[len(EXTERNAL_VOLUME_PREFIX) :].split("/", 1)[0]
    if not remainder:
        return None
    return Path(EXTERNAL_VOLUME_PREFIX + remainder)


def _repository_trees() -> list:
    """Every checkout of this repository: the tree this module was imported from
    plus every worktree git knows about (the main repository and the linked
    execution worktrees), resolved. A run launched from a worktree must not be
    able to write into the main checkout, or into another worktree, just because
    that tree is not the one the module happens to live in."""
    trees = [repository_root()]
    try:
        listing = subprocess.run(
            ["git", "-C", str(repository_root()), "worktree", "list", "--porcelain"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        for line in listing.stdout.splitlines():
            if line.startswith("worktree "):
                trees.append(Path(line[len("worktree ") :]))
    except (OSError, subprocess.SubprocessError):
        pass
    resolved = []
    for tree in trees:
        try:
            candidate = tree.resolve()
        except (OSError, RuntimeError):
            continue
        if candidate not in resolved:
            resolved.append(candidate)
    return resolved


def _inside_repository(path: Path) -> bool:
    """Whether `path` resolves inside any checkout of the repository (symlinks
    followed, so the legacy `output/phase18/runtime` link to the volume resolves
    outside)."""
    try:
        target = Path(path).resolve()
    except (OSError, RuntimeError):
        return False
    return any(target.is_relative_to(tree) for tree in _repository_trees())


def check_runtime_root(path=None) -> dict:
    """Mount-safety, placement and capacity findings for the resolved runtime root.

    A `BLOCKED` finding means what the pre-Phase-18 contracts say it means: the
    configured location names an external volume that is not mounted, or it
    would put runtime bytes inside the repository tree; the correct response is
    to stop rather than to invent an internal replacement path.
    """
    description = describe_runtime_root()
    target = Path(path) if path is not None else default_runtime_root()
    mount = _volume_mount_point(target)
    blocked: list[str] = []

    if mount is not None and not mount.is_dir():
        blocked.append(
            f"configured runtime root {target} names external volume {mount}, which "
            "is not mounted; stop BLOCKED rather than creating an internal "
            "replacement path"
        )
    inside = _inside_repository(target)
    if inside:
        blocked.append(
            f"configured runtime root {target} resolves inside the repository tree "
            f"{repository_root()}; Phase 18 runtime bytes live on the external volume "
            "named by data/phase18_runtime_root.txt (storage policy v2), never in the "
            "tracked tree; stop BLOCKED"
        )

    warnings: list[str] = []
    if mount is None:
        warnings.append(
            f"runtime root {target} is not on an external volume; the operator's rule "
            "keeps every Phase 18 run byte on /Volumes/Brandon_Washington (recorded, not blocking)"
        )

    existing = target
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    usage = shutil.disk_usage(existing) if existing.exists() else None

    return {
        "resolved_root": str(target),
        "description": description,
        "external_volume": str(mount) if mount is not None else None,
        "external_volume_mounted": None if mount is None else bool(mount.is_dir()),
        "on_external_volume": mount is not None,
        "inside_repository": inside,
        "warnings": warnings,
        "nearest_existing_ancestor": str(existing),
        "free_bytes": None if usage is None else int(usage.free),
        "total_bytes": None if usage is None else int(usage.total),
        "blocked": blocked,
        "usable": not blocked,
    }


def storage_policy_document() -> dict:
    """The machine-readable storage policy (v2) for launch manifests and reviews."""
    return {
        "policy": "phase18_execution_storage_policy_v2",
        "supersedes": "phase18_execution_storage_policy_v1",
        "resolution_order": [
            PHASE18_RUNTIME_ROOT_ENV,
            PHASE18_RUNTIME_ROOT_POINTER,
            DEFAULT_PHASE18_RUNTIME_ROOT,
        ],
        "worktree_resolution_order": [
            PHASE18_WORKTREE_ROOT_ENV,
            PHASE18_WORKTREE_ROOT_POINTER,
            DEFAULT_PHASE18_WORKTREE_ROOT,
        ],
        "identity_rule": STORAGE_IDENTITY_RULE,
        "logical_identity_is_path_independent": True,
        "hard_coded_volume_paths_forbidden": (
            "no contract, schedule or bundle identity may contain a /Volumes/... "
            "path; the resolved root appears only in manifests as a diagnostic"
        ),
        "absent_external_volume_rule": (
            "a configured root naming an unmounted /Volumes/... volume is BLOCKED; "
            "never silently create an internal replacement path"
        ),
        "internal_tree_rule": (
            "a runtime root that resolves inside the repository tree is BLOCKED; "
            "runtime bytes, checkpoints and execution worktrees live on the external "
            "volume named by the pointer files"
        ),
        "preferred_location": (
            "the verified external volume for every reproducible byte, recorded "
            "through the pointer files; compact evidence stays tracked under reports/"
        ),
    }


__all__ = [
    "DEFAULT_PHASE18_RUNTIME_ROOT",
    "DEFAULT_PHASE18_WORKTREE_ROOT",
    "EXTERNAL_VOLUME_PREFIX",
    "PHASE18_RUNTIME_ROOT_ENV",
    "PHASE18_RUNTIME_ROOT_POINTER",
    "PHASE18_WORKTREE_ROOT_ENV",
    "PHASE18_WORKTREE_ROOT_POINTER",
    "STORAGE_IDENTITY_RULE",
    "Phase18StorageError",
    "check_runtime_root",
    "default_runtime_root",
    "default_worktree_root",
    "describe_runtime_root",
    "describe_worktree_root",
    "repository_root",
    "storage_policy_document",
]
