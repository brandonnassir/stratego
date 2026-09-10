# Phase 18 execution-storage policy (v2)

Adopted 2026-09-09 by the operator. **Supersedes
[`phase18_execution_storage_policy_v1.md`](phase18_execution_storage_policy_v1.md)
(2026-09-02).** It changes no result, no contract and no gate status, and it
authorizes no run. It restores, for Phase 18, the storage mechanism every phase
before it used.

## What v1 got wrong

Phases 6b, 9, 10, 10b, 13 and 14 kept their production bytes on the external
volume `/Volumes/Brandon_Washington/` and recorded the location in a tracked
one-line pointer file (`data/phase9_rollout_root.txt`,
`data/phase10_corpus_root.txt`, …), resolved in code with an environment
override and a mount check that stops `BLOCKED` when the volume is absent.

v1 directed Phase 18's execution worktrees and runtime bytes to
`output/phase18/worktrees/` and `output/phase18/runtime/` **inside the
repository on the internal disk**, and the G3 pilot driver enforced that by
refusing any runtime root outside the canonical tree. The result: the Gate G3
pilot, its repeat, and eight operator addenda wrote ~25 GiB to the internal
disk, four execution worktrees were created beside the repository and four more
beneath it, and **nothing from Phase 18 existed on the external volume** (its
last backup tars, 2026-08-25/26, predate the phase).

## Locations (v2)

```text
main repository        /Users/brandonwashington/Dev/Github/stratego/gpt_agent   (unchanged; code + tracked evidence only)
runtime bytes          /Volumes/Brandon_Washington/stratego_phase18/runtime      via data/phase18_runtime_root.txt
execution worktrees    /Volumes/Brandon_Washington/stratego_phase18/worktrees    via data/phase18_worktree_root.txt
G2 artifacts           /Volumes/Brandon_Washington/stratego_phase18/artifacts    (relocated; closed gate)
tracked evidence       unchanged: reports/phase18/, instructions/, scripts/, stratego_project_docs/
```

Resolution order, implemented in `stratego/training/phase18_storage.py` on the
Phase 10 precedent (`stratego/training/phase10_storage.py`):

```text
STRATEGO_PHASE18_RUNTIME_ROOT       explicit per-process override
data/phase18_runtime_root.txt       the recorded durable redirect (the external volume)
output/phase18/runtime              the repository default — legacy, a symlink to the volume
```

(`STRATEGO_PHASE18_WORKTREE_ROOT` / `data/phase18_worktree_root.txt` /
`output/phase18/worktrees` resolve the worktree root the same way.)

## Rules

1. **The main repository does not move and holds no run bytes.** Code, contracts,
   decisions, manifests and compact evidence stay tracked in their existing
   locations. Nothing in this policy relocates a tracked artifact.
2. **Runtime bytes go to the runtime root the pointer names.** A runtime root that
   resolves inside the repository tree is `BLOCKED`; a root naming an unmounted
   `/Volumes/...` volume is `BLOCKED`. Neither case falls back to an internal path.
3. **Execution worktrees are created beneath the worktree root, one per frozen
   source commit, detached, verified clean before execution, and locked**
   (`git worktree lock --reason "external volume" <path>`) so an unmounted volume
   can never let `git worktree prune` drop their registration.
4. **Every launch manifest records the resolved runtime root, its storage source
   (`environment` / `pointer_file` / `repository_default`), the external volume
   and the execution worktree, absolute, as recorded facts of the run.** The
   root is a diagnostic, never an identity: a run's identity is its source
   commit, contract digest and bundle/receipt digests, so the same bytes copied
   to another volume are the same run.
5. **`.gitignore` keeps exactly three Phase 18 entries** — `artifacts/phase18`,
   `output/phase18/worktrees`, `output/phase18/runtime` — **without trailing
   slashes**, because those paths are now symlinks and a slash-terminated
   pattern never matches a symlink. `output/` itself stays un-ignored.
6. **Recorded absolute paths keep resolving.** Accepted evidence names the old
   locations: 58 references in 34 tracked files for the four G1/G2 worktrees and
   219 references in 61 tracked files on `phase18/g3-stage6b-harness` for
   `output/phase18/runtime` and `output/phase18/worktrees`. None of that evidence
   is retro-edited. Each old location beneath the repository
   (`output/phase18/{runtime,worktrees}`, `artifacts/phase18`) is a symlink to
   the new one, so every recorded path there, and every `Path(...).resolve()`
   comparison the G3 driver makes, still lands on the same bytes.
   **Amendment 2026-09-10 (operator request):** the four symlinks that stood
   *beside* the repository at `…/stratego/gpt_agent_phase18_{g1_exec,
   g1_confirm_exec,g2_exec,g2_raw_exec}` were removed so that nothing of the
   project sits outside `gpt_agent/`. Those 58 recorded absolute paths no longer
   resolve on this machine; the translation is mechanical — replace
   `…/stratego/gpt_agent_phase18_<name>` with
   `/Volumes/Brandon_Washington/stratego_phase18/worktrees/gpt_agent_phase18_<name>`,
   also reachable as `gpt_agent/output/phase18/worktrees/gpt_agent_phase18_<name>` —
   and the migration record carries the map. Nothing operational used the
   sibling paths: the two G2 scripts only stamp them into closed manifests and
   compare them at a launch-manifest stage that already resolved through the
   link to the volume path.

## The 2026-09-09 archival migration

The migration v1 §"No historical worktree may be moved" demanded was carried
out on 2026-09-09 and is recorded in
[`storage_migration_2026-09-09/phase18_storage_migration_record_v1.json`](storage_migration_2026-09-09/phase18_storage_migration_record_v1.json).
Method, in order: sha256 manifest of every file in every set (`.DS_Store`
excluded) → `rsync -a` copy to the volume → sha256 manifest of every copy →
byte-identical comparison → worktrees re-attached with `git worktree repair`
and locked, HEAD and porcelain status re-verified → symlink placed at each old
location → the internal originals moved to `~/.Trash/stratego_phase18_migration_20260909/`
(recoverable until the Trash is emptied; that emptying is the operator's
separate, final step).

| set | old location (now a symlink) | new location | files | bytes | manifest sha256 |
|---|---|---|---:|---:|---|
| `runtime` | `…/stratego/gpt_agent/output/phase18/runtime` | `…/stratego_phase18/runtime` | 5,585 | 25.38 GiB | `53f37b6cfb41ce8e…` |
| `artifacts` | `…/stratego/gpt_agent/artifacts/phase18` | `…/stratego_phase18/artifacts` | 72 | 196.9 MiB | `6261d547fb3ab5a6…` |
| `wt_gpt_agent_phase18_g1_exec` | `…/stratego/gpt_agent_phase18_g1_exec` | `…/stratego_phase18/worktrees/gpt_agent_phase18_g1_exec` | 2,058 | 302.7 MiB | `0e71515b61d23b5e…` |
| `wt_gpt_agent_phase18_g1_confirm_exec` | `…/stratego/gpt_agent_phase18_g1_confirm_exec` | `…/stratego_phase18/worktrees/gpt_agent_phase18_g1_confirm_exec` | 1,466 | 166.1 MiB | `87fa549f8f3aab5d…` |
| `wt_gpt_agent_phase18_g2_exec` | `…/stratego/gpt_agent_phase18_g2_exec` | `…/stratego_phase18/worktrees/gpt_agent_phase18_g2_exec` | 1,516 | 190.9 MiB | `7cbf06bfebb78bac…` |
| `wt_gpt_agent_phase18_g2_raw_exec` | `…/stratego/gpt_agent_phase18_g2_raw_exec` | `…/stratego_phase18/worktrees/gpt_agent_phase18_g2_raw_exec` | 1,536 | 191.3 MiB | `60069d2de7dc5ae2…` |
| `wt_g3-design` | `…/stratego/gpt_agent/output/phase18/worktrees/g3-design` | `…/stratego_phase18/worktrees/g3-design` | 1,589 | 192.7 MiB | `ea00dfe1ac458d59…` |
| `wt_g3-stage6b` | `…/stratego/gpt_agent/output/phase18/worktrees/g3-stage6b` | `…/stratego_phase18/worktrees/g3-stage6b` | 1,780 | 218.8 MiB | `09b33653c0b54f5f…` |
| `wt_g3_pilot_exec` | `…/stratego/gpt_agent/output/phase18/worktrees/g3_pilot_exec` | `…/stratego_phase18/worktrees/g3_pilot_exec` | 1,610 | 193.0 MiB | `963a3b0ebd23b799…` |
| `wt_g3_pilot_exec_v2` | `…/stratego/gpt_agent/output/phase18/worktrees/g3_pilot_exec_v2` | `…/stratego_phase18/worktrees/g3_pilot_exec_v2` | 1,612 | 193.0 MiB | `c97317fa8a9284e8…` |
| **total** | | | **18,824** | **27.18 GiB** (29,183,874,060 bytes) | |

Unique bytes protected by the move: `gpt_agent_phase18_g1_exec` holds the Gate
G1 arm evaluations and game chunks under the git-ignored
`checkpoints/phase8/phase18_g1_evaluation/` plus `phase18_g1_candidate_v1.pt`
(116 files, ~24 MiB) that exist nowhere else; they travelled inside the worktree
and are listed separately in the record. The two pilot worktrees' untracked
`reports/phase18/g3_pilot/*.json` are byte-identical to tracked copies on
`phase18/g3-stage6b-harness`.

## Operating notes

- New execution worktree: `git worktree add --detach "$(cat data/phase18_worktree_root.txt)/<name>" <frozen-commit>`
  then `git worktree lock --reason "external volume" <path>`.
- New run: pass nothing and the driver resolves `data/phase18_runtime_root.txt`;
  to redirect one process, set `STRATEGO_PHASE18_RUNTIME_ROOT`.
- Volume unmounted: `git worktree list` shows the eight worktrees as prunable but
  locked; the driver stops `BLOCKED` at manifest time. Mount the volume; do not
  create an internal replacement path.
- Historical evidence continues to name the old paths; that is correct and
  intended. The old→new map in the migration record is the authoritative
  translation should the symlinks ever be removed.
