"""The Mac mini's packing script, all the way to a version you can play."""

import json
import shutil
import subprocess
import sys

import pytest

from webapp2 import versions
from webapp2.versions import VersionFolder

from .conftest import ROOT
from .test_versions import NEW_LABEL, own_engine, save, small_model, trained  # noqa: F401

SCRIPTS = ROOT / "webapp2" / "for_the_mac_mini"


@pytest.fixture
def mac_mini(tmp_path):
    """A stand-in for the training computer: the fixed engine and the two scripts."""
    project = tmp_path / "mac_mini"
    own_engine(project)  # puts it in project/code
    tools = project / "tools"
    tools.mkdir()
    shutil.copy(SCRIPTS / "make_version_folder.py", tools)
    shutil.copy(ROOT / "webapp2" / "ai_player.py", tools)

    def pack(model, *options, code=project / "code"):
        return subprocess.run(
            [sys.executable, str(tools / "make_version_folder.py"), str(model),
             "--code", str(code), "--to", str(project / "out"), *options],
            capture_output=True, text=True, cwd=project, timeout=300,
        )

    pack.out = project / "out"
    return pack


def test_a_packed_model_drops_straight_in(mac_mini, trained, tmp_path, monkeypatch):  # noqa: F811
    playable = dict(trained, observation_version=NEW_LABEL, optimizer_state={"step": 1})
    model = save({"model": playable, "global_step": 5}, tmp_path / "night.pt")
    done = mac_mini(model, "--name", "Step 3, night 1", "--changed", "Played itself for 10 hours.",
                    "--boards", "walled_in", "--look-ahead", '{"boards": 2, "moves": 2, "seconds": 20}')
    assert done.returncode == 0, done.stdout + done.stderr
    assert "bomb notes        fixed" in done.stdout

    monkeypatch.setattr(versions, "SETTLE_SECONDS", 0.05)
    drop = VersionFolder(tmp_path / "ai_versions")
    drop.folder.mkdir()
    shutil.copy(mac_mini.out / "step_3_night_1.zip", drop.folder)
    try:
        drop.wait_until_ready()
        [row] = drop.list()
        assert row["state"] == "ready", row["problem"]
        assert row["name"] == "Step 3, night 1" and row["warnings"] == []
        assert row["said"] == ["Played itself for 10 hours."]
        assert any("walled in" in change for change in row["changes"])
        assert any("after the bomb fix" in change for change in row["changes"])
        assert "Brings its own code." in row["changes"]
        assert drop.version(row["policy_id"]).look_ahead["boards"] == 2
    finally:
        drop.close()


def test_it_can_leave_the_code_out(mac_mini, trained, tmp_path):  # noqa: F811
    model = save(trained, tmp_path / "m.pt", observation_version=NEW_LABEL)
    done = mac_mini(model, "--name", "Plain", "--changed", "x", "--look-ahead", "none", "--no-code")
    assert done.returncode == 0, done.stdout + done.stderr
    folder = mac_mini.out / "plain"
    assert sorted(file.name for file in folder.iterdir()) == ["about.json", "model.pt"]
    assert json.loads((folder / "about.json").read_text())["bomb_hint"] == "fixed"


def test_an_older_model_can_go_without_the_newer_code(mac_mini, small_model, tmp_path):  # noqa: F811
    """The way out the script itself suggests has to work."""
    old = save(small_model, tmp_path / "old.pt")
    done = mac_mini(old, "--name", "Phase 9", "--changed", "x", "--look-ahead", "none", "--no-code")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "not tried here" in done.stdout
    folder = mac_mini.out / "phase_9"
    assert json.loads((folder / "about.json").read_text())["bomb_hint"] == "old"
    assert not (folder / "code").exists()


def test_mix_ups_are_refused_and_leave_nothing_behind(mac_mini, small_model, tmp_path):  # noqa: F811
    old = save(small_model, tmp_path / "old.pt")
    refused = mac_mini(old, "--name", "Old", "--changed", "x")
    assert refused.returncode != 0 and "Not packed" in refused.stderr
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a model")
    refused = mac_mini(broken, "--name", "Broken", "--changed", "x")
    assert refused.returncode != 0 and "can't be read" in refused.stderr
    assert not mac_mini.out.exists() or not any(mac_mini.out.iterdir())
