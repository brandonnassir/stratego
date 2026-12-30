"""Dropping a file or folder into `ai_versions/` is all it takes."""

import gc
import json
import os
import random
import shutil
import zipfile
from pathlib import Path

import pytest
import torch
from stratego.engine.actions import decode_action
from stratego.engine.constants import EVALUATION_RULES_V2
from stratego.engine.legal_moves import legal_actions
from stratego.engine.state import create_game
from stratego.engine.transition import apply_action
from stratego.model.architecture_configs import candidate_config
from stratego.model.checkpoint import build_checkpoint_payload
from stratego.model.production_model import ProductionModel

from webapp2 import versions
from webapp2.ai_player import VersionFileError, read_look_ahead
from webapp2.bomb_fix import FIXED, OLD
from webapp2.opponents import OpponentSeat
from webapp2.own_code import OwnCodeError
from webapp2.setup_sources import generate_setup
from webapp2.versions import Version, VersionFolder, unpack_version, what_changed

from .conftest import SNAPSHOTS

NEW_LABEL = "observation_v2_2_127ch"


@pytest.fixture(scope="session")
def small_model():
    """An untrained model of the project's own kind. Small, so tests stay quick."""
    return build_checkpoint_payload(ProductionModel(candidate_config("C0")))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, "SETTLE_SECONDS", 0.05)
    place = tmp_path / "ai_versions"
    place.mkdir()
    drop = VersionFolder(place)
    yield drop
    drop.close()


def save(payload, path, **changes):
    torch.save(dict(payload, **changes), path)
    return path


def about(place, **values):
    place.mkdir(exist_ok=True)
    (place / "about.json").write_text(json.dumps(values))


def only(folder):
    folder.wait_until_ready()
    [row] = folder.list()
    return row


def shifted(payload, amount=0.01):
    """The same kind of model with different weights."""
    weights = {name: tensor + amount for name, tensor in payload["state_dict"].items()}
    return dict(payload, state_dict=weights)


# -- dropping things in --------------------------------------------------------


def test_a_bare_model_file_is_enough(folder, small_model):
    save(small_model, folder.folder / "phase19_step2.pt")
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    assert row["name"] == "Phase19 step2" and row["compared_with"] == "Current version"
    assert row["changes"][0].startswith("New model")
    assert any("Smaller network" in change for change in row["changes"])
    assert row["test"]["games"] == 4


def test_an_untrained_model_gets_a_warning(folder, small_model):
    save(small_model, folder.folder / "blank.pt")
    row = only(folder)
    assert row["state"] == "ready"
    assert row["test"]["wins"] >= 3 or any("random moves" in w for w in row["warnings"])


def test_a_folder_says_what_changed_in_its_own_words(folder, small_model):
    place = folder.folder / "step2"
    about(place, name="Phase 19, step 2", made="2026-12-31", look_ahead="none",
          what_changed=["Learned on random boards.", "Two thirds have a walled-in flag."])
    save(small_model, place / "weights.pt", observation_version=NEW_LABEL,
         rules_version="stratego_project_v2")
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    assert row["name"] == "Phase 19, step 2" and row["made"] == "2026-12-31"
    assert row["said"] == ["Learned on random boards.", "Two thirds have a walled-in flag."]
    text = " ".join(row["changes"])
    assert "after the bomb fix" in text and "new rules" in text and "without look-ahead" in text


def test_the_second_new_model_is_compared_with_the_first(folder, small_model):
    save(small_model, folder.folder / "first.pt", observation_version=NEW_LABEL)
    folder.wait_until_ready()
    save(shifted(small_model), folder.folder / "second.pt", observation_version=NEW_LABEL)
    folder.wait_until_ready()
    newest = folder.list()[0]
    assert newest["name"] == "Second" and newest["compared_with"] == "First"
    assert not any("bomb" in change for change in newest["changes"])


def test_replacing_a_file_makes_a_new_version_with_a_fresh_score(folder, small_model):
    file = save(small_model, folder.folder / "best.pt")
    before = only(folder)["fingerprint"]
    save(shifted(small_model), file)
    row = only(folder)
    assert row["fingerprint"] != before
    assert any("replaced an earlier one" in change for change in row["changes"])
    assert not any("Same model" in change for change in row["changes"])


def test_the_same_model_under_two_names_is_one_version(folder, small_model):
    save(small_model, folder.folder / "a.pt")
    save(small_model, folder.folder / "b.pt", creation_timestamp="2027-01-01T00:00:00+00:00")
    folder.wait_until_ready()
    one, two = folder.list()
    assert one["fingerprint"] == two["fingerprint"] and one["policy_id"] != two["policy_id"]


def test_changing_only_the_words_keeps_the_score(folder, small_model):
    place = folder.folder / "v"
    about(place, name="Old name")
    save(small_model, place / "model.pt")
    before = only(folder)["fingerprint"]
    about(place, name="New name", what_changed="Better words.")
    row = only(folder)
    assert row["name"] == "New name" and row["fingerprint"] == before


def test_removing_a_version_takes_it_off_the_list(folder, small_model):
    file = save(small_model, folder.folder / "gone.pt")
    only(folder)
    file.unlink()
    assert folder.list() == []


def test_it_is_still_known_after_a_restart(folder, small_model):
    save(small_model, folder.folder / "kept.pt")
    first = only(folder)
    again = VersionFolder(folder.folder)
    [row] = again.list()  # no waiting and no second test game
    assert row["state"] == "ready" and row["first_seen"] == first["first_seen"]
    assert row["changes"] == first["changes"]


# -- things that go wrong ------------------------------------------------------


def test_a_half_copied_file_waits_and_then_works(folder, small_model, tmp_path):
    whole = save(small_model, tmp_path / "whole.pt").read_bytes()
    file = folder.folder / "arriving.pt"
    file.write_bytes(whole[: len(whole) // 2])
    assert folder.list()[0]["state"] == "copying"
    folder.wait_until_ready()
    assert folder.list()[0]["state"] == "problem"
    file.write_bytes(whole)
    assert only(folder)["state"] == "ready"


@pytest.mark.parametrize(
    "values, says",
    [
        ({"look_ahead": "huge"}, "look_ahead"),
        ({"boards": "nice ones"}, "boards"),
        ({"bomb_hint": "maybe"}, "bomb_hint"),
        ({"model": "../secret.pt"}, "isn't there"),
        ({"varied_moves": -1}, "varied_moves"),
        ({"same_model_as": "phase 3"}, "same_model_as"),
    ],
)
def test_a_wrong_setting_is_explained(folder, small_model, values, says):
    place = folder.folder / "v"
    about(place, **values)
    save(small_model, place / "model.pt")
    row = only(folder)
    assert row["state"] == "problem" and says in row["problem"]


def test_a_misspelled_setting_is_pointed_out(folder, small_model):
    place = folder.folder / "v"
    about(place, look_ahaed="none")
    save(small_model, place / "model.pt")
    assert any("look_ahaed" in warning for warning in only(folder)["warnings"])


def test_broken_or_empty_folders_are_explained(folder):
    (folder.folder / "empty").mkdir()
    (folder.folder / "words").mkdir()
    (folder.folder / "words" / "about.json").write_text("{ name: oops")
    folder.wait_until_ready()
    problems = {row["file"]: row["problem"] for row in folder.list()}
    assert "no model file" in problems["empty"] and "about.json" in problems["words"]


def test_unknown_inputs_are_refused_unless_explained(folder, small_model):
    place = folder.folder / "v"
    place.mkdir()
    save(small_model, place / "model.pt", observation_version="observation_v9")
    row = only(folder)
    assert row["state"] == "problem" and "observation_v9" in row["problem"]
    about(place, bomb_hint="fixed")
    assert only(folder)["state"] == "ready"


def test_a_late_model_with_the_old_label_gets_a_warning(folder, small_model):
    save(small_model, folder.folder / "late.pt", creation_timestamp="2027-01-05T00:00:00+00:00")
    assert any("bomb_hint" in warning for warning in only(folder)["warnings"])


def test_a_damaged_log_is_set_aside(folder, small_model):
    save(small_model, folder.folder / "a.pt")
    (folder.folder / "versions_log.json").write_text("not json")
    assert only(folder)["state"] == "ready"
    assert (folder.folder / "versions_log.damaged.json").is_file()


# -- zips ----------------------------------------------------------------------


def test_a_zipped_folder_is_unpacked(folder, small_model, tmp_path):
    inside = tmp_path / "make" / "Phase 19 step 3"
    about(inside.parent, x=1)  # not included
    about(inside, name="Step 3")
    save(small_model, inside / "model.pt")
    with zipfile.ZipFile(folder.folder / "Phase 19 step 3-2026-001.zip", "w") as archive:
        for file in inside.iterdir():
            archive.write(file, f"Phase 19 step 3/{file.name}")
    row = only(folder)
    assert row["name"] == "Step 3" and row["file"] == "Phase 19 step 3"
    assert not list(folder.folder.glob("*.zip"))


def test_a_zip_cant_write_outside_its_folder(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../escaped.txt", "x")
    with pytest.raises(VersionFileError):
        unpack_version(bad, tmp_path)
    assert not (tmp_path.parent / "escaped.txt").exists()


# -- playing -------------------------------------------------------------------


def moves_against_random(player, seed, side, cap=80):
    red = generate_setup("library", 0, 10 + seed)["setup"]
    blue = generate_setup("library", 1, 20 + seed)["setup"]
    rules, name = EVALUATION_RULES_V2, f"g{seed}"
    state = create_game(red, blue, rules=rules, game_id=name)
    seat = OpponentSeat(
        player, game_id=name, red_setup=red, blue_setup=blue, rules=rules, policy_seed=1
    )
    draws, chosen = random.Random(seed), []
    while not state.terminal and state.total_moves < cap:
        if state.acting_player == side:
            chosen.append(seat.choose(state)[0])
            apply_action(state, chosen[-1])
        else:
            apply_action(state, draws.choice(legal_actions(state)))
    return chosen


@pytest.fixture(scope="session")
def trained():
    """A real trained model if this computer has one, relabelled as a new one."""
    files = sorted(SNAPSHOTS.glob("*.pt"))
    if not files:
        pytest.skip("no trained model here")
    return torch.load(files[-1], map_location="cpu", weights_only=True)


def own_engine(place: Path, label=NEW_LABEL) -> None:
    """The game's engine with the bomb fix made in its source, as a new export would have."""
    code = place / "code"
    shutil.copytree(
        webapp_engine(), code / "stratego", ignore=shutil.ignore_patterns("__pycache__")
    )
    moves = code / "stratego" / "engine" / "legal_moves.py"
    text = moves.read_text()
    head, tail = text.split("def adjacent_attack_opportunities", 1)
    test = "if not record.alive or record.true_type in IMMOVABLE_TYPES:"
    assert tail.count(test) == 1
    moves.write_text(head + "def adjacent_attack_opportunities" + tail.replace(test, "if not record.alive:"))
    if label is None:
        return
    constants = code / "stratego" / "engine" / "constants.py"
    text = constants.read_text()
    old = 'OBSERVATION_VERSION = "observation_v2_1_127ch"'
    assert text.count(old) == 1
    constants.write_text(text.replace(old, f'OBSERVATION_VERSION = "{label}"'))


def webapp_engine() -> Path:
    import webapp2

    return webapp2.ENGINE_ROOT / "stratego"


def test_a_folder_with_its_own_code_plays_like_the_built_in_fix(folder, trained):
    """The fix made in the engine's source and the fix made here have to agree."""
    for name in ("with_code", "without_code"):
        place = folder.folder / name
        about(place, look_ahead="none")
        save(trained, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(folder.folder / "with_code")
    folder.wait_until_ready()
    rows = {row["file"]: row for row in folder.list()}
    assert [row["state"] for row in rows.values()] == ["ready", "ready"], rows
    assert rows["with_code"]["fingerprint"] != rows["without_code"]["fingerprint"]
    assert rows["with_code"]["test"]["wins"] >= 3

    outside = folder.player(rows["with_code"]["policy_id"])
    inside = folder.player(rows["without_code"]["policy_id"])
    assert outside.helper.settings["model"] == "model.pt"
    assert inside.bomb_hint == FIXED
    total = 0
    for seed in range(4):
        side = seed % 2
        moves = moves_against_random(inside, seed, side, cap=200)
        assert moves == moves_against_random(outside, seed, side, cap=200)
        total += len(moves)
    assert total > 150


def test_look_ahead_works_through_the_helper_too(folder, trained):
    place = folder.folder / "deep"
    about(place, look_ahead={"boards": 2, "moves": 1, "seconds": 20})
    save(trained, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(place)
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    player = folder.player(row["policy_id"])
    red = generate_setup("library", 0, 1)["setup"]
    blue = generate_setup("library", 1, 2)["setup"]
    seat = OpponentSeat(player, game_id="g", red_setup=red, blue_setup=blue,
                        rules=EVALUATION_RULES_V2, policy_seed=1)
    seat.choose(create_game(red, blue, rules=EVALUATION_RULES_V2, game_id="g"))
    assert seat.report() == {"moves": 1, "looked_ahead": 1, "problems": {}}


def test_a_helper_that_crashes_is_restarted_mid_game(folder, small_model):
    place = folder.folder / "v"
    about(place, look_ahead="none")
    save(small_model, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(place)
    player = folder.player(only(folder)["policy_id"])
    expected = moves_against_random(player, 1, 0, cap=40)
    original, asked = player.helper.move, []

    def fragile(game, quick=False):
        asked.append(1)
        if len(asked) == 6:
            player.helper._program.kill()
        return original(game, quick=quick)

    player.helper.move = fragile
    assert moves_against_random(player, 1, 0, cap=40) == expected


def test_a_game_is_finished_against_the_ai_it_started_with(folder, small_model, tmp_path):
    """Replacing a folder mid-game must not swap the opponent."""
    place = folder.folder / "v"
    about(place, look_ahead="none")
    save(small_model, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(place)
    first = only(folder)
    expected = moves_against_random(folder.player(first["policy_id"]), 1, 0, cap=60)

    player = folder.player(first["policy_id"])
    original, asked = player.helper.move, []

    def replaced_meanwhile(game, quick=False):
        asked.append(1)
        if len(asked) == 5:
            save(shifted(small_model), place / "model.pt", observation_version=NEW_LABEL)
            folder.wait_until_ready()
            assert only(folder)["fingerprint"] != first["fingerprint"]
        return original(game, quick=quick)

    player.helper.move = replaced_meanwhile
    assert moves_against_random(player, 1, 0, cap=60) == expected
    assert len(asked) > 5

    # If its program dies now, the game says so. It doesn't carry on as someone else.
    player.helper.move = original
    player.helper.stop()
    with pytest.raises(OwnCodeError, match="changed or removed after this game started"):
        moves_against_random(player, 1, 0, cap=4)


def test_new_code_around_the_same_model_is_noticed(folder, small_model):
    place = folder.folder / "v"
    about(place, name="Nightly", look_ahead="none")
    save(small_model, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(place)
    before = only(folder)["fingerprint"]
    with open(place / "code" / "stratego" / "__init__.py", "a") as file:
        file.write("\n# a change\n")
    row = only(folder)
    assert row["fingerprint"] != before
    assert row["changes"][:2] == ["Same model as the one it replaced.", "Its own code changed."]


def test_an_unused_helper_program_stops(folder, small_model):
    place = folder.folder / "v"
    about(place, look_ahead="none")
    save(small_model, place / "model.pt", observation_version=NEW_LABEL)
    own_engine(place)
    program = folder.player(only(folder)["policy_id"]).helper._program
    assert program.poll() is None
    shutil.rmtree(place)
    folder.look()
    gc.collect()
    assert program.poll() is not None


def test_a_model_that_doesnt_fit_its_code_is_explained(folder, small_model):
    place = folder.folder / "v"
    about(place, look_ahead="none")
    save(small_model, place / "model.pt", observation_version=NEW_LABEL)
    shutil.copytree(webapp_engine(), place / "code" / "stratego",
                    ignore=shutil.ignore_patterns("__pycache__"))
    row = only(folder)
    assert row["state"] == "problem"
    assert "the model file doesn't fit the code in its folder" in row["problem"]


def test_code_and_model_have_to_agree_about_the_bomb_fix(folder, small_model):
    """A mix-up plays badly without any error, so it is refused with the way out."""
    old_model_new_code = folder.folder / "old_model"
    about(old_model_new_code, look_ahead="none")
    own_engine(old_model_new_code, label=None)
    save(small_model, old_model_new_code / "model.pt")
    new_model_old_code = folder.folder / "old_code"
    about(new_model_old_code, look_ahead="none", bomb_hint="fixed")
    save(small_model, new_model_old_code / "model.pt")
    shutil.copytree(webapp_engine(), new_model_old_code / "code" / "stratego",
                    ignore=shutil.ignore_patterns("__pycache__"))
    folder.wait_until_ready()
    rows = {row["file"]: row for row in folder.list()}
    assert {row["state"] for row in rows.values()} == {"problem"}
    assert "marked as trained before it" in rows["old_model"]["problem"]
    assert "doesn't have the fix" in rows["old_code"]["problem"]

    # Saying what's true makes it playable.
    about(old_model_new_code, look_ahead="none", bomb_hint="fixed")
    folder.wait_until_ready()
    rows = {row["file"]: row for row in folder.list()}
    assert rows["old_model"]["state"] == "ready"


def test_phase_8_training_files_can_be_dropped_in(folder, small_model):
    """Phase 8's trainer keeps its model under a different name than Phase 9's."""
    save({"warmstart_checkpoint_version": 1, "model": small_model}, folder.folder / "phase8.pt")
    save({"trainer": 1, "model_state": small_model}, folder.folder / "phase9.pt")
    folder.wait_until_ready()
    one, two = folder.list()
    assert one["state"] == two["state"] == "ready" and one["fingerprint"] == two["fingerprint"]


def test_a_zip_with_a_name_thats_taken_is_explained(folder, small_model, tmp_path):
    made = tmp_path / "made" / "v"
    made.mkdir(parents=True)
    save(small_model, made / "model.pt")
    shutil.make_archive(str(tmp_path / "v"), "zip", tmp_path / "made")
    shutil.copy(tmp_path / "v.zip", folder.folder / "v.zip")
    folder.wait_until_ready()
    shutil.copy(tmp_path / "v.zip", folder.folder / "v.zip")
    folder.wait_until_ready()
    rows = {row["file"]: row for row in folder.list()}
    assert rows["v"]["state"] == "ready"
    assert rows["v.zip"]["state"] == "problem"
    assert "already something called v in ai_versions" in rows["v.zip"]["problem"]


def test_a_custom_player_can_do_everything_itself(folder):
    place = folder.folder / "custom"
    about(place, name="My own player")
    (place / "player.py").write_text(
        "print('chatter on the output must not confuse the game')\n"
        "class Player:\n"
        "    def choose(self, state):\n"
        "        from stratego.engine.legal_moves import legal_actions\n"
        "        return max(legal_actions(state))\n"
        "def load(folder, settings):\n"
        "    return Player()\n"
    )
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    state = create_game(
        generate_setup("library", 0, 11)["setup"], generate_setup("library", 1, 21)["setup"],
        rules=EVALUATION_RULES_V2,
    )
    player = folder.player(row["policy_id"])
    assert moves_against_random(player, 1, 0, cap=1) == [max(legal_actions(state))]


def test_code_that_fails_is_explained(folder):
    place = folder.folder / "bad"
    place.mkdir()
    (place / "player.py").write_text("def load(folder, settings):\n    raise RuntimeError('no luck')\n")
    row = only(folder)
    assert row["state"] == "problem" and "no luck" in row["problem"]


def test_the_current_model_can_play_from_other_boards(folder):
    if versions.current_facts()["weights"] is None:
        pytest.skip("the current version isn't on this computer")
    about(folder.folder / "walled", same_model_as="current", boards="walled_in")
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    assert row["changes"][0] == "Same model as Current version."
    assert row["fingerprint"] != versions.current_fingerprint()
    assert folder.setup_for(row["policy_id"], 1, 5)["provenance"]["source"] == "walled_in"
    assert folder.player(row["policy_id"]).bomb_hint == OLD


def test_a_version_can_bring_its_own_list_of_boards(folder, small_model):
    from stratego.engine.setup import random_setup
    from stratego.setups.identity import orient_setup

    place = folder.folder / "v"
    about(place, boards="boards.json", look_ahead="none")
    boards = [list(random_setup(random.Random(seed), 0)) for seed in range(5)]
    (place / "boards.json").write_text(json.dumps(boards))
    save(small_model, place / "model.pt")
    row = only(folder)
    assert row["state"] == "ready", row["problem"]
    drawn = {tuple(folder.setup_for(row["policy_id"], 1, seed)["setup"]) for seed in range(60)}
    assert drawn == {tuple(orient_setup(board, 1)) for board in boards}

    (place / "boards.json").write_text(json.dumps([boards[0][:-1]]))
    assert "isn't legal" in only(folder)["problem"]


# -- small parts ---------------------------------------------------------------


def test_look_ahead_settings():
    assert read_look_ahead("none") is None
    assert read_look_ahead(None) == read_look_ahead("normal")
    assert read_look_ahead({"boards": 16})["boards"] == 16
    for wrong in ("deep", {"depth": 3}, {"boards": 0}, 7):
        with pytest.raises(VersionFileError):
            read_look_ahead(wrong)


def test_a_restart_with_no_differences_says_so():
    facts = versions.current_facts()
    facts["weights"] = "x"
    assert what_changed(facts, facts, "Step 1") == ["Same model as Step 1."]
    nothing = dict(facts, weights=None)
    assert what_changed(nothing, nothing, "Step 1")[0].startswith("Plays the same as Step 1")


def test_ids_stay_safe_and_unique(tmp_path, small_model):
    ids = set()
    for name in ("Phase 19!.pt", "phase_19.pt", "..weird name...pt"):
        file = save(small_model, tmp_path / name)
        ids.add(Version(file).id)
        assert os.path.basename(Version(file).id) == Version(file).id
    assert len(ids) == 3
    assert decode_action(0) == (0, 0)


# -- varied moves --------------------------------------------------------------


def test_the_varied_moves_experiment_stays_as_brandon_set_it():
    """Experiment 1 is fixed at 0.1 (December 30, 2026). Try another value in a new folder."""
    place = versions.VERSIONS_FOLDER / "current_version_varied_moves"
    version = Version(place)
    assert (version.varied_moves, version.varied_within) == (0.1, 0.1)
    assert version.same_model and version.boards == "library"
    if versions.current_facts()["weights"]:
        assert version.fingerprint == "30b6631f0c2f"
        assert Version(place.parent / "current_version_walled_in_flag").fingerprint == "a0969298ce69"
        assert versions.current_fingerprint() == "4aa96da0e642"


def test_varied_moves_never_leave_the_near_equal_ones():
    from types import SimpleNamespace

    from webapp2.ai_player import pick_varied

    counts = {}
    for number in range(4000):
        state = SimpleNamespace(game_id=f"g{number}", total_moves=7)
        move = pick_varied(state, [1, 2, 3, 4], [0.50, 0.45, 0.39, -0.2],
                           favorite=1, amount=0.1, within=0.1)
        counts[move] = counts.get(move, 0) + 1
        assert move == pick_varied(state, [1, 2, 3, 4], [0.50, 0.45, 0.39, -0.2],
                                   favorite=1, amount=0.1, within=0.1)
    assert set(counts) == {1, 2}
    assert 0.33 < counts[2] / 4000 < 0.43  # exp(-0.5) against 1


def test_the_current_version_varies_and_the_game_writes_it_down(monkeypatch):
    from webapp2 import phase15

    if not phase15.available():
        pytest.skip("the current version isn't on this computer")
    monkeypatch.setitem(phase15.get_search_player().time_caps, phase15.MODE_SELECTED, 60.0)
    place = versions.VERSIONS_FOLDER
    varied = versions.build_player(Version(place / "current_version_varied_moves"))
    plain = phase15.build_phase15_policy(phase15.POLICY_IDS[phase15.MODE_SELECTED])
    changed = asked = 0
    for seed in range(4):
        red = generate_setup("library", 0, 50 + seed)["setup"]
        blue = generate_setup("library", 1, 60 + seed)["setup"]
        state = create_game(red, blue, rules=EVALUATION_RULES_V2, game_id=f"vary{seed}")
        rules = dict(game_id=f"vary{seed}", red_setup=red, blue_setup=blue,
                     rules=EVALUATION_RULES_V2, policy_seed=1)
        seat, twin = OpponentSeat(varied, **rules), OpponentSeat(plain, **rules)
        draws, expected = random.Random(seed), []
        while not state.terminal and state.total_moves < 50:
            if state.acting_player == 0:
                favorite, action = twin.choose(state)[0], seat.choose(state)[0]
                if action != favorite:
                    expected.append({"move": state.total_moves + 1, "played": action,
                                     "favorite": favorite})
            else:
                action = draws.choice(legal_actions(state))
            apply_action(state, action)
        assert seat.report()["varied"] == expected and "varied" not in twin.report()
        changed += len(expected)
        asked += seat.moves
    assert 0 < changed < asked / 2
