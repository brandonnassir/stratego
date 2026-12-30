"""The game over HTTP, the way the browser plays it."""

import json
import random
import threading
import urllib.error
import urllib.request

import pytest

from webapp2 import server, versions
from webapp2.recorder import GameFolder
from webapp2.session import SessionStore


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A running server with its own empty folders. Returns a function that calls it."""
    games = GameFolder(tmp_path / "my_games", drive_pattern=str(tmp_path / "no-drive"))
    monkeypatch.setattr(server, "STORE", SessionStore(games))
    monkeypatch.setattr(versions, "FOLDER", versions.VersionFolder(tmp_path / "ai_versions"))
    running = server.Server(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(method, path, body=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{running.server_port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            method=method,
        )
        try:
            with opener.open(request, timeout=60) as answer:
                return json.loads(answer.read())
        except urllib.error.HTTPError as error:
            return {"status": error.code, **json.loads(error.read())}

    call.games = games
    yield call
    running.shutdown()
    running.server_close()


def finish(call, game, seed=1):
    draws = random.Random(seed)
    while not game["board"]["terminal"]:
        source = draws.choice(sorted(game["legal"]))
        squares = game["board"]["squares"]
        targets = game["legal"][source]
        attacks = [t for t in targets if squares[t]["piece"]]
        target = draws.choice(attacks or targets)
        game = call("POST", f"/api/games/{game['game_id']}/move",
                    {"source": int(source), "destination": target})
        assert "error" not in game, game
    return game


def test_a_whole_game_ends_up_in_my_games(site):
    game = site("POST", "/api/games", {"opponent_policy": "tactical_rule_based", "human_player": "blue"})
    assert game["recording"]["why_not"] == ["it was against a rule-based bot"]
    assert site("GET", "/api/my-games")["games"] == []
    game = finish(site, game)
    assert game["recording"]["saved"]["saved"] is True
    [saved] = site("GET", "/api/my-games")["games"]
    assert saved["color"] == "blue" and saved["name"] == "Tactical bot"
    assert saved["moves"] == game["board"]["total_moves"]


def test_leaving_a_game_saves_nothing(site):
    game = site("POST", "/api/games", {"opponent_policy": "random_legal"})
    site("DELETE", f"/api/games/{game['game_id']}")
    assert site("GET", "/api/my-games")["games"] == []
    assert not site.games.folder.exists()


def test_a_failed_save_is_retried_without_anyone_asking(site):
    """Even if you go straight on to the next game or delete the old one."""
    site.games.folder.write_text("a file where the folder should be")
    game = site("POST", "/api/games", {"opponent_policy": "tactical_rule_based"})
    game = finish(site, game)
    assert game["recording"]["saved"]["saved"] is False
    site("DELETE", f"/api/games/{game['game_id']}")  # moving on must not lose it
    assert site.games.games() == []
    site.games.folder.unlink()
    site("GET", "/api/versions")  # the setup page asks for this every few seconds
    assert [saved["number"] for saved in site.games.games()] == [1]
    site("GET", "/api/versions")
    assert len(site.games.games()) == 1


def test_the_page_gets_standard_rules_and_a_next_game(site):
    meta = site("GET", "/api/meta")
    assert meta["standard_rules"] == "standard" and meta["rules_presets"][0]["key"] == "standard"
    labels = [policy["label"] for policy in meta["policies"]]
    assert all(labels) and "Strategic bot" in labels
    coming = site("GET", "/api/versions")["next_game"]
    if coming is not None:
        assert coming["name"] == "Current version" and coming["color"] == "red"
        assert coming["games_to_play"] == 10


def test_the_next_game_moves_on_to_the_newest_version(monkeypatch, site):
    scores = {}
    monkeypatch.setattr(server, "preferred_phase15_policy_id", lambda: "phase15_search_selected")
    monkeypatch.setattr(
        site.games, "score_of", lambda fp, games=None: {"counted": scores.get(fp, 0), "next_color": "red"}
    )
    rows = [
        {"policy_id": f"version_{n}", "name": n, "fingerprint": n, "games_to_play": 20, "state": "ready"}
        for n in ("newest", "older")
    ]
    start = versions.current_fingerprint()
    assert server.next_game(rows)["name"] == "Current version"
    scores[start] = 10
    assert server.next_game(rows)["name"] == "newest"
    scores["newest"] = 20
    assert server.next_game(rows)["name"] == "older"
    scores["older"] = 20
    assert server.next_game(rows)["name"] == "newest"
    assert server.next_game([])["name"] == "Current version"


def test_an_update_while_it_runs_asks_for_a_restart(site, monkeypatch):
    assert site("GET", "/api/meta")["restart_needed"] is False
    assert site("GET", "/api/versions")["restart_needed"] is False
    monkeypatch.setattr(server, "_STARTED_WITH", server._STARTED_WITH[1:])
    assert site("GET", "/api/versions")["restart_needed"] is True


def test_folders_only_open_for_known_names(site):
    assert site("POST", "/api/open-folder", {"which": "/etc"})["status"] == 400
    answer = site("POST", "/api/open-folder", {"which": "my_games"})
    assert answer["folder"].endswith("my_games")


def test_an_opponent_that_isnt_there_is_a_clear_error(site):
    answer = site("POST", "/api/games", {"opponent_policy": "version_gone_1234"})
    assert answer["status"] == 400 and "isn't in the ai_versions folder" in answer["error"]


def test_two_people_and_watching_still_work_and_arent_saved(site):
    host = site("POST", "/api/matches", {"name": "Ann", "side": "red"})
    guest = site("POST", f"/api/matches/{host['match_id']}/join", {"name": "Bo"})
    assert guest["you"]["player"] == "blue"
    watched = site("POST", "/api/spectate", {
        "red_policy": "basic_heuristic", "blue_policy": "tactical_rule_based",
    })
    while not watched["finished"]:
        watched = site("POST", f"/api/spectate/{watched['game_id']}/advance", {"plies": 120})
    assert watched["red"]["name"] == "Basic bot"
    assert site("GET", "/api/my-games")["games"] == []
