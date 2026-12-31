"""Finished games are saved, unfinished ones never are, and the score is right."""

import json
import os

import pytest
from stratego.evaluation.phase16.operator_log import operator_series_summary, read_log

from webapp2 import recorder
from webapp2.recorder import DriveCopy, GameFolder, replays_correctly, verdict

from .conftest import OLD_RULES, card, play_to_the_end


def files(folder):
    return sorted(p.name for p in folder.folder.glob("*")) if folder.folder.is_dir() else []


def test_a_finished_game_is_saved_by_itself(new_game, games):
    session = new_game(seed=1)
    play_to_the_end(session)
    assert session.saved["saved"] and session.saved["number"] == 1
    [name] = files(games)
    assert name.startswith("game_0001_") and name.endswith(f"_you_{games.games()[0]['you']}.json")

    record = json.loads((games.folder / name).read_text())
    assert record["counts"] and record["why_not"] == []
    assert record["use"] == "scoring only, never training"
    assert record["actions"] == session.state.action_history
    assert record["ai_version"]["fingerprint"] == "abc123"
    assert replays_correctly(record, session.state.rules)
    # One thinking time per move, for both sides.
    assert sum(len(times) for times in record["move_seconds"].values()) == record["ply_count"]


def test_an_unfinished_game_leaves_nothing_behind(new_game, games):
    session = new_game(seed=2)
    play_to_the_end(session, stop_after=60)
    assert not session.state.terminal and session.saved is None
    assert files(games) == []


def test_the_projects_own_reader_understands_the_files(new_game, games):
    for seed in (1, 2, 3):
        play_to_the_end(new_game(seed=seed, human=seed % 2), seed=seed)
    records = [read_log(games.folder / name)[0] for name in files(games)]
    summary = operator_series_summary(records)
    score = games.score_of("abc123")
    assert summary["games"] == 3
    assert round(100 * summary["machine_ewr"]) == score["ai_score"]


def test_the_total_never_starts_over(new_game, games):
    """A new version has its own count, but the total covers every finished game."""
    play_to_the_end(new_game(seed=1), seed=1)
    play_to_the_end(new_game(seed=2, who=card(fingerprint="def456", name="Newer")), seed=2)
    session = new_game(seed=4)
    play_to_the_end(session, stop_after=20)
    session.undo()
    play_to_the_end(session)
    total = games.total()
    assert total["games"] == 3 == total["you"] + total["ai"] + total["draws"]
    assert games.score_of("def456")["counted"] == games.score_of("abc123")["counted"] == 1
    assert session.recording()["total"] == total


def test_a_taken_back_move_makes_it_practice(new_game, games):
    session = new_game(seed=4)
    play_to_the_end(session, stop_after=20)
    session.undo()
    assert session.recording()["why_not"] == ["you took back a move"]
    play_to_the_end(session)
    record = json.loads(next(games.folder.glob("*.json")).read_text())
    assert record["counts"] is False and record["takebacks"] == 1
    assert sum(len(times) for times in record["move_seconds"].values()) == record["ply_count"]
    assert games.score_of("abc123")["counted"] == 0
    assert games.score_of("abc123")["not_counted"] == 1


def test_the_first_ending_is_final(new_game, games):
    session = new_game(seed=1)
    play_to_the_end(session)
    first = games.games()
    session.undo()
    assert not session.state.terminal and session.recording()["already_saved"]
    play_to_the_end(session, seed=99)
    assert session.state.terminal and games.games() == first


@pytest.mark.parametrize(
    "conditions, reason",
    [
        ({"who": card(kind="bot", series=None)}, "it was against a rule-based bot"),
        ({"practice": True}, "you marked it as practice"),
        ({"rules": OLD_RULES}, "it used the old rules"),
        ({"this_computer": False}, "it was played from another device"),
    ],
)
def test_what_doesnt_count_is_saved_with_the_reason(new_game, games, conditions, reason):
    play_to_the_end(new_game(seed=6, **conditions))
    [game] = games.games()
    assert game["counts"] is False and game["why_not"] == [reason]


def test_a_save_that_fails_is_reported_and_tried_again(new_game, games):
    games.folder.write_text("a file where the folder should be")
    session = new_game(seed=1)
    play_to_the_end(session)
    assert session.saved["saved"] is False and "couldn't write" in session.saved["problem"]
    games.folder.unlink()
    session.save_if_finished()
    assert session.saved["saved"] and len(files(games)) == 1


def test_a_crash_while_writing_never_leaves_half_a_game(new_game, games, monkeypatch):
    session = new_game(seed=1)
    with monkeypatch.context() as broken:
        def crash(*_):
            raise OSError("power cut")

        broken.setattr(recorder.os, "replace", crash)
        play_to_the_end(session)
    assert session.saved["saved"] is False
    assert games.games() == [] and not list(games.folder.glob("game_*"))
    session.save_if_finished()
    assert [game["number"] for game in games.games()] == [1]


def test_a_game_that_doesnt_replay_isnt_saved(new_game, games, monkeypatch):
    session = new_game(seed=1)
    monkeypatch.setattr(recorder, "replays_correctly", lambda *_: False)
    play_to_the_end(session)
    assert session.saved["saved"] is False and files(games) == []


def test_tampering_with_a_record_is_noticed(new_game, games):
    session = new_game(seed=1)
    play_to_the_end(session)
    record = json.loads(next(games.folder.glob("*.json")).read_text())
    rules = session.state.rules
    assert replays_correctly(record, rules)
    assert not replays_correctly(dict(record, actions=record["actions"][:-1]), rules)
    other = dict(record["result"], winner="red" if record["result"]["winner"] == "blue" else "blue")
    assert not replays_correctly(dict(record, result=other), rules)


def test_numbers_continue_and_are_never_reused(new_game, games):
    for seed in (1, 2):
        play_to_the_end(new_game(seed=seed), seed=seed)
    first = next(games.folder.glob("game_0001_*"))
    first.unlink()
    play_to_the_end(new_game(seed=3), seed=3)
    assert [game["number"] for game in games.games()] == [2, 3]


def test_a_damaged_file_is_shown_and_doesnt_break_the_score(new_game, games):
    play_to_the_end(new_game(seed=1))
    (games.folder / "game_0002_2026-12-30_you_won.json").write_text("{ half a fil")
    rows = games.games()
    assert [bool(row.get("unreadable")) for row in rows] == [False, True]
    assert games.score_of("abc123")["counted"] == 1
    assert len(games.scoreboard()) == 1


def test_scores_are_kept_per_version_and_colors_alternate(new_game, games):
    def next_color():
        return games.score_of("abc123")["next_color"]

    assert next_color() == "red"
    play_to_the_end(new_game(seed=1, human=0))
    assert next_color() == "blue"
    play_to_the_end(new_game(seed=2, human=1), seed=2)
    assert next_color() == "red"
    play_to_the_end(new_game(seed=3, who=card(fingerprint="def456", name="Newer")), seed=3)
    assert games.score_of("abc123")["counted"] == 2
    assert games.score_of("def456")["counted"] == 1
    assert [line["name"] for line in games.scoreboard()][0] == "Newer"


def won(count, of):
    return [{"you": "won"}] * count + [{"you": "lost"}] * (of - count)


def test_the_verdict_follows_the_finish_line():
    exam = {"games_to_play": 20, "series": "exam"}
    assert verdict(exam, won(1, 19)) == "1 more game to go"
    assert verdict(exam, won(2, 20)) == "You won 2 of the first 20. Goal reached!"
    assert verdict(exam, won(3, 20)) == "You won 3 of the first 20. The goal is 2 or fewer."
    start = {"games_to_play": 10, "series": "starting line"}
    assert verdict(start, won(6, 10)) == "You won 6 of the first 10. That's the starting line."


def test_games_are_copied_to_google_drive_when_its_there(tmp_path, new_game):
    project = tmp_path / "GoogleDrive-me" / "My Drive" / "stratego"
    project.mkdir(parents=True)
    folder = GameFolder(tmp_path / "games", str(tmp_path / "GoogleDrive-*" / "My Drive" / "stratego"))
    play_to_the_end(new_game(seed=1, folder=folder))
    folder.drive.wait()
    status = folder.drive.status()
    assert status["found"] and status["copied"] == 1 and status["waiting"] == 0
    [copy] = (project / "my_games").glob("*.json")
    assert copy.read_bytes() == (folder.folder / copy.name).read_bytes()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_drive_problem_never_stops_a_save(tmp_path, new_game):
    project = tmp_path / "drive"
    project.mkdir()
    project.chmod(0o500)
    folder = GameFolder(tmp_path / "games", str(project))
    play_to_the_end(new_game(seed=1, folder=folder))
    folder.drive.wait()
    assert len(folder.games()) == 1 and folder.drive.status()["problem"]


def test_a_drive_problem_is_reported(tmp_path):
    source = tmp_path / "games"
    source.mkdir()
    (source / "game_0001_x.json").write_text("{}")
    (tmp_path / "drive").mkdir()
    (tmp_path / "drive" / "my_games").write_text("in the way")
    copy = DriveCopy(source, str(tmp_path / "drive"))
    copy.start()
    copy.wait()
    assert copy.status()["problem"] and copy.status()["waiting"] == 1
