# Checkpoints / data storage migration (2026-09-09)

Operator-approved relocation of the bulky, reproducible or closed-phase bytes
beneath `checkpoints/` and `data/` to the external volume, following the
Phase 18 migration of the same day
(`reports/phase18/storage_migration_2026-09-09/`).

**Mirror root:** `/Volumes/Brandon_Washington/stratego_gpt_agent_checkpoints_data/` — the mirror repeats each item's repository-relative
path, and a symlink at every old path keeps repo-relative code paths and the
absolute paths recorded in evidence valid. Nothing tracked moved; no evidence
file was edited.

**Verification:** sha256 manifest of every file before the copy and of every copy
afterwards, byte-identical (15,171 files,
103,340,098,899 bytes; manifest sha256 `465aff6629ddf36b5720bb33863002d2ea6aab4252c14474c5aa75b7e10292ee`).
The full manifest and the cutover log sit at `/Volumes/Brandon_Washington/stratego_gpt_agent_checkpoints_data/_migration_2026-09-09/`.

**Internal originals:** `/Users/brandonwashington/.Trash/stratego_checkpoints_data_migration_20260909` — recoverable until the Trash is emptied.

| moved path (now a symlink) | kind | files | size |
|---|---|---:|---:|
| `checkpoints/phase17/RUN-2026-B/checkpoints` | directory | 535 | 32.40 GiB |
| `checkpoints/phase17/rehearsal` | directory | 10 | 0.59 GiB |
| `checkpoints/phase17/smoke_d10` | directory | 5 | 0.28 GiB |
| `checkpoints/phase15/b18_prefix_train.npy` | file | 1 | 5.72 GiB |
| `checkpoints/phase15/b24_prefix_train.npy` | file | 1 | 5.72 GiB |
| `checkpoints/phase15/b18_prefix_development.npy` | file | 1 | 0.95 GiB |
| `checkpoints/phase15/b24_prefix_development.npy` | file | 1 | 0.95 GiB |
| `checkpoints/phase15/b18_prefix_calibration.npy` | file | 1 | 0.72 GiB |
| `checkpoints/phase15/b24_prefix_calibration.npy` | file | 1 | 0.72 GiB |
| `checkpoints/phase11b/c1_features_dev.npy` | file | 1 | 0.03 GiB |
| `checkpoints/phase11b/c1_features_train.npy` | file | 1 | 0.39 GiB |
| `checkpoints/phase11b/c1_field_dev.npy` | file | 1 | 0.09 GiB |
| `checkpoints/phase11b/c1_field_train.npy` | file | 1 | 1.28 GiB |
| `checkpoints/phase11b/c1_penultimate_dev.npy` | file | 1 | 0.09 GiB |
| `checkpoints/phase11b/c1_penultimate_train.npy` | file | 1 | 1.28 GiB |
| `checkpoints/phase11b/hybrid_input_dev.npy` | file | 1 | 0.17 GiB |
| `checkpoints/phase11b/hybrid_input_train.npy` | file | 1 | 2.56 GiB |
| `checkpoints/phase9/agent05` | directory | 51 | 0.20 GiB |
| `checkpoints/phase9/agent06` | directory | 258 | 0.83 GiB |
| `checkpoints/phase9/agent07` | directory | 308 | 1.25 GiB |
| `checkpoints/phase9/archive` | directory | 17 | 0.17 GiB |
| `checkpoints/phase10` | directory | 592 | 0.07 GiB |
| `checkpoints/phase10b` | directory | 206 | 0.09 GiB |
| `checkpoints/phase11` | directory | 230 | 0.09 GiB |
| `checkpoints/phase13_rehearsal` | directory | 12 | 0.11 GiB |
| `checkpoints/phase14` | directory | 6 | 0.06 GiB |
| `data/stratego_phase6b` | directory | 552 | 29.83 GiB |
| `data/phase15/phase15_belief_corpus_v1` | directory | 69 | 7.45 GiB |
| `data/phase11b/common_corpus_v1` | directory | 15 | 1.38 GiB |
| `data/phase11` | directory | 12,291 | 0.77 GiB |

**Kept on the internal disk** (everything current works with the volume unplugged):

- checkpoints/phase8 (warm-start checkpoint, initialisation, manifest, agent04/06/07 outputs; Phase 18's reproduction inputs)
- checkpoints/phase9/selfplay_c1_v1.pt (+ agent01/02/08 records)
- checkpoints/phase11b/*.pt (Agent 1A/1B/1C heads, Agents 2-4 CNNs, the read-only Phase 9 copy)
- checkpoints/phase12/phase9_c1_readonly_copy.pt
- checkpoints/phase15/*.pt, *_source_identity.json, phase15_search_candidate_v1.json, *_development_probabilities.npy
- checkpoints/phase16 (tracked candidate JSONs + arms/)
- checkpoints/phase17/RUN-2026-B/exports (25 byte-verified candidates) and telemetry.jsonl
- data/stratego_phase8 (the accepted Phase 8 corpus named by data/warmstart_corpus_root.txt)
- data/phase15/phase15_belief_corpus_v1_manifest.json, data/setups, data/phase16, data/phase17, every pointer file

**Consequences:** re-training the Phase 11b/15 belief models, re-evaluating the
Phase 17 joint checkpoints or Phase 9 learner checkpoints, or reading the Phase 6b
shards needs the volume mounted; a missing symlink target shows as a broken link,
never as silently different bytes. `.gitignore` patterns whose target is now a
symlink carry no trailing slash.
