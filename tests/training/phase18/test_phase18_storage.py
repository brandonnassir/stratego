"""Regression: Phase 18 storage resolves like Phases 8/9/10 and never puts run
bytes on the internal disk.

Policy v1 (2026-09-02) pinned runtime data beneath the repository and the G3
driver refused anything else, which is how 25 GB of Gate G3 output landed on
the internal disk while the external volume held nothing from Phase 18. These
tests pin the restored precedent: a tracked pointer file names the external
root, the environment overrides it per process, an absent external volume is
`BLOCKED`, and a root inside the tracked tree is `BLOCKED`.
"""

from pathlib import Path

from stratego.training import phase18_storage as st


class TestResolution:
    def test_resolution_order_is_the_accepted_precedent(self):
        policy = st.storage_policy_document()
        assert policy["resolution_order"] == [
            "STRATEGO_PHASE18_RUNTIME_ROOT",
            "data/phase18_runtime_root.txt",
            "output/phase18/runtime",
        ]
        assert policy["worktree_resolution_order"] == [
            "STRATEGO_PHASE18_WORKTREE_ROOT",
            "data/phase18_worktree_root.txt",
            "output/phase18/worktrees",
        ]
        assert policy["supersedes"] == "phase18_execution_storage_policy_v1"

    def test_environment_override_wins(self, monkeypatch):
        monkeypatch.setenv(st.PHASE18_RUNTIME_ROOT_ENV, "/tmp/phase18-somewhere")
        assert st.default_runtime_root() == Path("/tmp/phase18-somewhere")
        assert st.describe_runtime_root()["source"] == "environment"
        monkeypatch.setenv(st.PHASE18_WORKTREE_ROOT_ENV, "/tmp/phase18-worktrees")
        assert st.default_worktree_root() == Path("/tmp/phase18-worktrees")
        assert st.describe_worktree_root()["source"] == "environment"

    def test_the_tracked_pointer_files_name_the_external_volume(self, monkeypatch):
        """The durable redirect is the external volume, not the internal disk."""
        monkeypatch.delenv(st.PHASE18_RUNTIME_ROOT_ENV, raising=False)
        monkeypatch.delenv(st.PHASE18_WORKTREE_ROOT_ENV, raising=False)
        for describe in (st.describe_runtime_root, st.describe_worktree_root):
            description = describe()
            assert description["source"] == "pointer_file"
            assert description["pointer_value"].startswith("/Volumes/Brandon_Washington/stratego_phase18/")
            assert description["root"] == description["pointer_value"]

    def test_the_repository_default_is_used_when_nothing_redirects(self, monkeypatch):
        monkeypatch.delenv(st.PHASE18_RUNTIME_ROOT_ENV, raising=False)
        monkeypatch.setattr(st, "PHASE18_RUNTIME_ROOT_POINTER", "data/phase18_runtime_root.does_not_exist.txt")
        description = st.describe_runtime_root()
        assert description["source"] == "repository_default"
        assert description["root"] == str(st.repository_root() / st.DEFAULT_PHASE18_RUNTIME_ROOT)


class TestPlacement:
    def test_an_absent_external_volume_is_blocked(self, monkeypatch):
        monkeypatch.setenv(st.PHASE18_RUNTIME_ROOT_ENV, "/Volumes/NotMountedPhase18/runtime")
        report = st.check_runtime_root()
        assert not report["usable"]
        assert report["blocked"] and "BLOCKED" in report["blocked"][0]
        assert report["external_volume"] == "/Volumes/NotMountedPhase18"
        assert report["external_volume_mounted"] is False

    def test_a_root_inside_the_repository_tree_is_blocked(self, monkeypatch):
        """The v1 mistake, now a hard stop: run bytes never land in the tracked tree."""
        monkeypatch.setenv(st.PHASE18_RUNTIME_ROOT_ENV, str(st.repository_root() / "output" / "phase18" / "scratch_runtime"))
        report = st.check_runtime_root()
        assert not report["usable"]
        assert report["inside_repository"] is True
        assert "inside the repository tree" in report["blocked"][0] and "BLOCKED" in report["blocked"][0]

    def test_a_root_outside_the_repository_is_usable(self, tmp_path, monkeypatch):
        monkeypatch.setenv(st.PHASE18_RUNTIME_ROOT_ENV, str(tmp_path / "runtime"))
        report = st.check_runtime_root()
        assert report["usable"]
        assert report["external_volume"] is None
        assert report["inside_repository"] is False
        assert report["free_bytes"] > 0

    def test_an_explicit_path_is_checked_the_same_way(self, tmp_path):
        assert st.check_runtime_root(tmp_path / "g3_pilot_v9")["usable"]
        assert not st.check_runtime_root(st.repository_root() / "output" / "phase18" / "g3_pilot_v9")["usable"]

    def test_every_checkout_of_the_repository_counts_as_inside(self, tmp_path, monkeypatch):
        """A run launched from an execution worktree must not be able to write into the
        main checkout, or into another worktree, just because the module lives elsewhere."""
        main, other = tmp_path / "main_checkout", tmp_path / "some_worktree"
        monkeypatch.setattr(st, "_repository_trees", lambda: [main, other])
        assert not st.check_runtime_root(main / "output" / "phase18" / "runtime_x")["usable"]
        assert not st.check_runtime_root(other / "output" / "phase18" / "runtime_x")["usable"]
        assert st.check_runtime_root(tmp_path / "elsewhere" / "runtime_x")["usable"]

    def test_the_git_worktree_listing_includes_this_checkout(self):
        trees = st._repository_trees()
        assert st.repository_root().resolve() in trees
        assert all(tree.is_absolute() for tree in trees)

    def test_an_internal_root_is_recorded_as_off_the_volume_but_not_blocked(self, tmp_path):
        report = st.check_runtime_root(tmp_path / "g3_pilot_v9")
        assert report["usable"] and report["on_external_volume"] is False
        assert report["warnings"] and "not on an external volume" in report["warnings"][0]
        volume = st.check_runtime_root(Path("/Volumes/NotMountedPhase18/runtime"))
        assert volume["on_external_volume"] is True and volume["warnings"] == []


class TestIdentityRule:
    def test_a_path_is_never_an_identity(self):
        policy = st.storage_policy_document()
        assert policy["logical_identity_is_path_independent"] is True
        assert "never an identity" in policy["identity_rule"]
        assert "BLOCKED" in policy["absent_external_volume_rule"]
        assert "BLOCKED" in policy["internal_tree_rule"]
