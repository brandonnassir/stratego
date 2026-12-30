"""A second computer has to end up with exactly the same models."""

import hashlib

import pytest

from webapp2 import get_models, phase15


@pytest.fixture
def two_models(monkeypatch):
    def row(name, content):
        return ((name,), hashlib.sha256(content).hexdigest())

    monkeypatch.setattr(get_models, "NEEDED", {"current_version/a.pt": row("a.pt", b"right")})
    monkeypatch.setattr(get_models, "OPTIONAL", {"b.pt": row("b.pt", b"other")})


def test_it_takes_the_file_with_the_right_fingerprint(two_models, tmp_path):
    for folder, content in (("old", b"wrong"), ("new", b"right")):
        (tmp_path / "project" / folder).mkdir(parents=True)
        (tmp_path / "project" / folder / "a.pt").write_bytes(content)
    (tmp_path / "project" / "circle").symlink_to(tmp_path / "project")
    outcome = get_models.get_models([tmp_path / "project"], tmp_path / "models")
    assert outcome["current_version/a.pt"].startswith("copied from")
    assert outcome["b.pt"] == "not found"
    assert (tmp_path / "models/current_version/a.pt").read_bytes() == b"right"
    again = get_models.get_models([], tmp_path / "models")
    assert again["current_version/a.pt"] == "already here"


def test_a_different_file_with_the_same_name_is_never_used(two_models, tmp_path):
    (tmp_path / "a.pt").write_bytes(b"wrong")
    outcome = get_models.get_models([tmp_path], tmp_path / "models")
    assert outcome["current_version/a.pt"] == "only found a different file with that name"
    assert not (tmp_path / "models").exists()


def test_the_current_version_is_found_in_either_place(tmp_path, monkeypatch):
    monkeypatch.delenv(phase15.DROP_ENV_VAR, raising=False)
    monkeypatch.setattr(phase15, "DEFAULT_DROP_ROOT", tmp_path)
    assert phase15.drop_root() == phase15.BUNDLED_ROOT
    assert phase15.candidate_path().is_file()
    (tmp_path / phase15.CANDIDATE_FILENAME).write_text("{}")
    assert phase15.drop_root() == tmp_path
