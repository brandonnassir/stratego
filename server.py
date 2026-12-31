"""A dependency-free HTTP front end for the Stratego reference engine.

Runs on `http.server` alone. The project pins numpy, pytest and psutil for the
engine and torch for training; a browser UI is not a good reason to add a web
framework to that list, and the API here is small enough that the stdlib is
genuinely the simpler choice.

Bound to the loopback interface by default. `--lan` binds every interface so a
second player on the same wi-fi can open the page, and prints the addresses to
hand them. That is opt-in for a reason: single-player games carry no
authentication at all, so on a shared or untrusted network the loopback default
is the safe one.

    python3 -m webapp2.server --port 8000
    python3 -m webapp2.server --lan          # two players, same wi-fi

Two-player matches do have a credential. Claiming a seat mints a bearer token
which every read and every move must present in the ``X-Match-Token`` header;
the token is what tells the payload builder *which observer is asking*, so one
player can never be served the other's view of the board. Tokens stay out of
the query string because the access log below echoes the request line.

Routes
------
    GET    /                          the application shell
    GET    /static/<file>             client assets
    GET    /api/meta                  piece, policy, board and network data
    POST   /api/setups                generate one setup from a named source

    POST   /api/games                 start a game against a computer opponent
    GET    /api/games/<id>            current position from the human's viewpoint
    POST   /api/games/<id>/move       apply one human move, then the opponent's reply
    POST   /api/games/<id>/undo       take back the last human move and the reply
    DELETE /api/games/<id>            discard a game

    GET    /api/versions              what's in ai_versions/, and the next game to play
    GET    /api/my-games              saved games and the score per version
    POST   /api/open-folder           show one of those two folders in the Finder

    GET    /api/matches               lobby: matches on this server
    POST   /api/matches               open a match and take a seat
    POST   /api/matches/<code>/join   take the free seat
    POST   /api/matches/<code>/reclaim take over a seat nobody is answering for
    POST   /api/matches/<code>/setup  submit your arrangement
    GET    /api/matches/<code>        your view; `?since=N` holds the request open
    POST   /api/matches/<code>/move   apply one move for your seat
    POST   /api/matches/<code>/undo   request, accept, decline or withdraw a takeback
    DELETE /api/matches/<code>        give up your seat
"""

import argparse
import errno
import ipaddress
import json
import mimetypes
import re
import secrets
import socket
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from stratego.engine.setup import SetupError
from stratego.engine.transition import IllegalActionError, TerminalStateError

from . import versions
from .catalog import (
    RULES_PRESETS,
    STANDARD_RULES,
    TIERS,
    meta_document,
    opponent_card,
    policy_catalog,
)
from .match import (
    MAX_WAIT_SECONDS,
    MatchAuthError,
    MatchError,
    MatchStore,
)
from .neural import (
    NeuralOpponentError,
    PHASE9_POLICY_ID,
    build_opponent_policy,
    copy_ready as phase9_copy_ready,
    preload as preload_phase9,
)
from .phase12 import (
    Phase12OpponentError,
    preferred_policy_id as preferred_phase12_policy_id,
    preload as preload_phase12,
)
from .opponents import OpponentError
from .own_code import OwnCodeError
from .phase15 import (
    Phase15OpponentError,
    preferred_policy_id as preferred_phase15_policy_id,
    preload as preload_phase15,
    unavailable_reason as phase15_unavailable_reason,
)
from .recorder import GOAL_GAMES, GOAL_YOUR_WINS
from .session import SessionError, SessionStore
from .spectate import MAX_ADVANCE_PLIES, SpectateError, SpectateStore
from .training_weights import TrainingWeightsError, manifest as training_manifest
from .setup_sources import (
    SetupSourceError,
    generate_setup,
    library_available,
    player_from_name,
    setup_from_placements,
)
from .views import game_payload, match_payload, spectate_payload

STATIC_ROOT = Path(__file__).resolve().parent / "static"


def _program_files() -> tuple:
    """The game's own code on disk: names, sizes and times."""
    here = Path(__file__).resolve().parent
    stamps = []
    for file in [*sorted(here.glob("*.py")), here / "engine" / "SOURCE.md"]:
        try:
            status = file.stat()
        except OSError:
            continue
        stamps.append((file.name, status.st_size, status.st_mtime_ns))
    return tuple(stamps)


_STARTED_WITH = _program_files()


def restart_needed() -> bool:
    """Whether the game was updated while it was running.

    The page is read from disk every time but this program isn't, so after an
    update the two don't match until it is started again. The page asks for that.
    """
    return _program_files() != _STARTED_WITH

#: Errors that mean "the request was wrong", not "the server is broken". Each
#: carries a message written for a human, so it is forwarded verbatim.
CLIENT_ERRORS = (
    SetupError,
    SetupSourceError,
    SessionError,
    SpectateError,
    MatchError,
    NeuralOpponentError,
    Phase12OpponentError,
    Phase15OpponentError,
    TrainingWeightsError,
    OpponentError,
    OwnCodeError,
    IllegalActionError,
    TerminalStateError,
    KeyError,
    ValueError,
)

_GAME_ROUTE = re.compile(r"^/api/games/([0-9a-f]{6,32})(?:/(move|undo))?$")
_WATCH_ROUTE = re.compile(r"^/api/spectate/([0-9a-f]{6,32})(?:/(advance))?$")

#: Join codes are the uppercase, glyph-unambiguous alphabet from `match.py`,
#: but the route accepts any case so a player can type theirs in lower case.
_MATCH_ROUTE = re.compile(
    r"^/api/matches/([A-Za-z0-9]{4,12})(?:/(join|reclaim|setup|move|undo))?$"
)

STORE = SessionStore()
MATCHES = MatchStore()
WATCHED = SpectateStore()

#: What `serve` actually bound, so `/api/meta` can tell the page which address
#: to put in front of the other player. Written once, before the server starts.
BINDING = {"host": "127.0.0.1", "port": 8000, "lan": False}


def _default_opponent_policy() -> str:
    return (
        preferred_phase15_policy_id()
        or preferred_phase12_policy_id()
        or (PHASE9_POLICY_ID if phase9_copy_ready() else None)
        or "tactical_rule_based"
    )


def _preload_phase9() -> None:
    try:
        info = preload_phase9()
        sys.stderr.write(
            f"  phase9   loaded {info['policy_id']} on {info['device']}\n"
        )
    except Exception as error:
        sys.stderr.write(f"  phase9   not loaded ({error})\n")


def _preload_phase12() -> None:
    try:
        info = preload_phase12()
        sys.stderr.write(
            f"  phase12  loaded {info['player_version']} "
            f"({info['default_mode']}) on {info['device']}\n"
        )
    except Exception as error:
        sys.stderr.write(f"  phase12  not loaded ({error})\n")


def _preload_phase15() -> None:
    reason = phase15_unavailable_reason()
    if reason is not None:
        sys.stderr.write(f"  phase15  not available ({reason})\n")
        return
    try:
        info = preload_phase15()
        sys.stderr.write(
            f"  phase15  loaded {info['player_version']} "
            f"({info['pairing_id']}, {info['selected_preset']}) on {info['device']}\n"
        )
    except Exception as error:
        sys.stderr.write(f"  phase15  not loaded ({error})\n")


def _report_training_weights() -> None:
    """List the local snapshots. Deliberately does not load them.

    There can be any number of these and most will not be played, so the cost
    of loading one is paid by the game that selects it.
    """
    try:
        entries = training_manifest()
    except Exception as error:  # pragma: no cover - listing should not fail
        sys.stderr.write(f"  weights  not listed ({error})\n")
        return
    if not entries:
        return
    names = ", ".join(entry["policy_id"] for entry in entries)
    sys.stderr.write(f"  weights  {len(entries)} training snapshot(s): {names}\n")


def _report_versions_and_games() -> None:
    """Read both folders once, so the first page load already knows them."""
    rows = versions.FOLDER.list()
    if rows:
        names = ", ".join(row["name"] for row in rows)
        sys.stderr.write(f"  versions {len(rows)} in ai_versions/: {names}\n")
    else:
        sys.stderr.write("  versions none in ai_versions/ yet\n")
    games = len(STORE.folder.games())
    STORE.folder.drive.start()
    STORE.folder.drive.wait(5)
    drive = STORE.folder.drive.status()
    where = "copied to Google Drive" if drive["found"] else "Google Drive folder not found here"
    sys.stderr.write(f"  games    {games} saved in my_games/ ({where})\n")


def _preload_opponents() -> None:
    # Search first: it is the default opponent when the copies are present, and
    # Phase 15 outranks Phase 12 when its frozen candidate is loadable.
    _preload_phase15()
    if preferred_phase12_policy_id() is not None:
        _preload_phase12()
    _preload_phase9()
    _report_training_weights()
    _report_versions_and_games()


class ApiError(Exception):
    """An error with an explicit HTTP status."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def _random_seed() -> int:
    """A seed no client can predict.

    `secrets`, not `random`. The opponent's concealed arrangement is a pure
    function of its seed, and `/api/setups` hands a client the seed it drew for
    the client's *own* arrangement -- so two draws from one Mersenne Twister
    means the disclosed seeds and the concealed one come out of the same
    recoverable stream. A cryptographic draw breaks that link; nothing else
    here depends on the sequence being reproducible.
    """
    return secrets.randbelow(2**31 - 1) + 1


def _require_int(payload: dict, key: str) -> int:
    if key not in payload:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"missing required field {key!r}")
    try:
        return int(payload[key])
    except (TypeError, ValueError):
        raise ApiError(
            HTTPStatus.BAD_REQUEST, f"field {key!r} must be an integer"
        ) from None


def _seed_from(payload: dict) -> int:
    seed = payload.get("seed")
    if seed in (None, ""):
        return _random_seed()
    try:
        return int(seed)
    except (TypeError, ValueError):
        raise ApiError(HTTPStatus.BAD_REQUEST, "seed must be an integer") from None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _probe_route_address() -> "str | None":
    """The address this host would use to reach the local network.

    A UDP socket is *connected* to a documentation address and then asked what
    the kernel chose as its own end. No packet is sent and nothing is resolved,
    so this works with no network reachable and costs nothing.
    """
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))  # TEST-NET-1: reserved, never routed
        return probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()


def _interface_addresses() -> "list[tuple[str, str]]":
    """Every IPv4 address on this host, with the interface carrying it.

    `psutil` is already pinned for the engine, so this costs no new dependency.
    Without it the route probe above is the fallback -- one address rather than
    all of them, which is the situation this function exists to fix.
    """
    try:
        import psutil
    except ImportError:
        return []
    try:
        entries = psutil.net_if_addrs()
    except Exception:  # pragma: no cover - psutil failing is not fatal here
        return []
    return [
        (name, address.address)
        for name, addresses in entries.items()
        for address in addresses
        if address.family == socket.AF_INET
    ]


def _bonjour_name() -> "str | None":
    """This Mac's `.local` name, which an iPhone can resolve.

    Worth offering because it survives a DHCP lease change, which a bare
    address does not. `socket.gethostname()` is not it -- that returns the DHCP
    name (`Mac-447.lan`), and the Bonjour name is only in the dynamic store.
    """
    if sys.platform != "darwin":
        return None
    try:
        import subprocess

        name = subprocess.run(
            ["scutil", "--get", "LocalHostName"],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout.strip()
    except Exception:
        return None
    return f"{name}.local" if name else None


def _local_addresses() -> "list[dict]":
    """Every address another device could dial, most useful first.

    The default route's address is the one a phone on the same wi-fi will use,
    so it leads. It is emphatically *not* the only answer: sharing a connection
    or plugging a phone in with a cable puts the two machines on a different
    link with a different address, and advertising only the route address sends
    the other player to a number their device has no way to reach.
    """
    route = _probe_route_address()
    pairs = _interface_addresses() or ([("", route)] if route else [])
    seen: set = set()
    entries: list[dict] = []

    for interface, address in pairs:
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError:
            continue
        if parsed.is_loopback or parsed.is_unspecified or address in seen:
            continue
        seen.add(address)
        primary = address == route
        entries.append(
            {
                "host": address,
                "interface": interface,
                "primary": primary,
                "label": (
                    "same network as this computer" if primary
                    else "a device plugged straight into this computer"
                    if parsed.is_link_local
                    else f"another network on this computer ({interface})"
                    if interface else "another network on this computer"
                ),
                # Sort key: the route first, then ordinary networks, and the
                # link-local addresses a cabled device uses last.
                "_rank": (0 if primary else 2 if parsed.is_link_local else 1),
            }
        )

    name = _bonjour_name()
    if name:
        entries.append(
            {
                "host": name,
                "interface": "",
                "primary": False,
                "label": "by name, so it still works if the address changes",
                "_rank": 1,
            }
        )

    entries.sort(key=lambda entry: (entry["_rank"], entry["host"]))
    for entry in entries:
        entry.pop("_rank")
    return entries


#: Resolved once, lazily: enumeration shells out for the Bonjour name and the
#: answer does not change per request.
_ADDRESS_CACHE: "list[dict] | None" = None


def share_targets() -> "list[dict]":
    """Addresses to hand the other player, or empty when bound to loopback.

    Each carries the full URL *including the port*, because the port is the
    thing that gets dropped: a bare address sends the browser to port 80 and
    the player sees a flat "cannot connect" with nothing to explain it.
    """
    global _ADDRESS_CACHE
    if not BINDING["lan"]:
        return []
    if _ADDRESS_CACHE is None:
        _ADDRESS_CACHE = _local_addresses()
    return [
        dict(entry, url=f"http://{entry['host']}:{BINDING['port']}/")
        for entry in _ADDRESS_CACHE
    ]


def endpoint_meta() -> dict:
    document = meta_document()
    document["library_available"] = library_available()
    document["policies"] = opponents_with_scores()
    document["next_game"] = next_game(versions.FOLDER.list())
    document["total"] = STORE.folder.total()
    document["restart_needed"] = restart_needed()
    document["network"] = {
        # Whether a second device can reach this server at all. The client uses
        # it to explain *why* two-player play is unavailable rather than just
        # failing when someone tries to open a match.
        "lan_enabled": bool(BINDING["lan"]),
        "port": BINDING["port"],
        "share_targets": share_targets(),
    }
    return document


def endpoint_generate_setup(payload: dict) -> dict:
    source = str(payload.get("source", "library"))
    player = player_from_name(payload.get("player", "red"))
    return generate_setup(source, player, _seed_from(payload), str(payload.get("split", "train")))


def _requested_setup(payload: dict, player: int) -> "tuple[list[int], dict]":
    """One player's own arrangement, from the editor or from a named source.

    Shared by the single-player start and a match seat's submission, so a
    hand-built board and a rolled one are validated exactly the same way in
    both modes. `setup_from_placements` and the samplers are the authorities on
    legality; nothing here decides it.
    """
    placements = payload.get("placements")
    if placements:
        setup = setup_from_placements(placements, player)
        # A client that rearranged a generated roll names it here, e.g.
        # "F12 / ... (edited)"; a fully hand-built board sends no label.
        label = str(payload.get("setup_label") or "hand-built")[:120]
        return list(setup), {"source": "manual", "label": label}

    generated = generate_setup(
        str(payload.get("setup_source", "library")),
        player,
        _seed_from(payload),
        str(payload.get("split", "train")),
    )
    return generated["setup"], generated["provenance"]


def _ai_setup(policy_id: str, player: int) -> dict:
    """The army an AI brings. A version may ask for its own kind of setups."""
    if not library_available():
        return generate_setup("bank", player, _random_seed())
    if versions.is_version_id(policy_id):
        return versions.FOLDER.setup_for(policy_id, player, _random_seed())
    return generate_setup("library", player, _random_seed())


def endpoint_create_game(payload: dict, this_computer: bool = True) -> dict:
    human_player = player_from_name(payload.get("human_player", "red"))
    opponent_player = 1 - human_player

    rules_key = str(payload.get("rules", STANDARD_RULES))
    if rules_key not in RULES_PRESETS:
        raise ApiError(
            HTTPStatus.BAD_REQUEST,
            f"unknown rules preset {rules_key!r}; expected one of {sorted(RULES_PRESETS)}",
        )

    policy_id = str(payload.get("opponent_policy") or _default_opponent_policy())
    policy = build_opponent_policy(policy_id)

    human_setup, human_provenance = _requested_setup(payload, human_player)
    opponent_generated = _ai_setup(policy_id, opponent_player)

    session = STORE.create(
        human_setup=human_setup,
        opponent_setup=opponent_generated["setup"],
        human_player=human_player,
        policy=policy,
        who=opponent_card(policy.policy_id, policy.policy_version),
        rules=RULES_PRESETS[rules_key],
        standard_rules=rules_key == STANDARD_RULES,
        practice=bool(payload.get("practice")),
        this_computer=this_computer,
        human_origin=human_provenance,
        opponent_origin=opponent_generated["provenance"],
        setup_provenance={
            "human": human_provenance,
            # The opponent's *source* is public; the arrangement it produced is
            # not, and is never serialised.
            "opponent": {
                "source": opponent_generated["provenance"]["source"],
                "label": "concealed",
            },
        },
    )
    return game_payload(session)



# ---------------------------------------------------------------------------
# Watching two opponents play
# ---------------------------------------------------------------------------


def endpoint_create_spectate(payload: dict) -> dict:
    """Open a machine-versus-machine game. Neither side is a seat.

    Both setups are generated here and neither is concealed: with no human
    player there is nobody to conceal them from, and a watcher who cannot see
    the armies is watching pieces shuffle for no reason.
    """
    rules_key = str(payload.get("rules", STANDARD_RULES))
    if rules_key not in RULES_PRESETS:
        raise ApiError(
            HTTPStatus.BAD_REQUEST,
            f"unknown rules preset {rules_key!r}; expected one of {sorted(RULES_PRESETS)}",
        )

    red_policy = str(payload.get("red_policy") or _default_opponent_policy())
    blue_policy = str(payload.get("blue_policy") or _default_opponent_policy())
    source = str(payload.get("setup_source", "library"))
    split = str(payload.get("split", "train"))

    generated = {
        player_name: generate_setup(source, player, _random_seed(), split)
        for player, player_name in ((0, "red"), (1, "blue"))
    }
    session = WATCHED.create(
        red_setup=generated["red"]["setup"],
        blue_setup=generated["blue"]["setup"],
        red_policy_id=red_policy,
        blue_policy_id=blue_policy,
        rules=RULES_PRESETS[rules_key],
        setup_provenance={
            name: entry["provenance"] for name, entry in generated.items()
        },
    )
    return spectate_payload(session)


def endpoint_spectate(game_id: str) -> dict:
    return spectate_payload(WATCHED.get(game_id))


def endpoint_spectate_advance(game_id: str, payload: dict) -> dict:
    """Play a bounded burst of plies, then hand back the position.

    The browser sets the pace: it asks for as many plies as its chosen speed
    needs and renders what comes back.
    """
    session = WATCHED.get(game_id)
    requested = payload.get("plies", 1)
    try:
        plies = int(requested)
    except (TypeError, ValueError):
        raise ApiError(HTTPStatus.BAD_REQUEST, "plies must be an integer") from None
    if plies < 1:
        raise ApiError(HTTPStatus.BAD_REQUEST, "plies must be at least 1")
    progress = session.advance(min(plies, MAX_ADVANCE_PLIES))
    document = spectate_payload(session)
    document["advanced"] = progress["played"]
    return document


def endpoint_game(game_id: str) -> dict:
    session = STORE.get(game_id)
    # Asking for a finished game again is also how a failed save is retried.
    session.save_if_finished()
    return game_payload(session)


# ---------------------------------------------------------------------------
# AI versions and saved games
# ---------------------------------------------------------------------------


def opponents_with_scores() -> "list[dict]":
    """Every opponent you can pick, with the score so far for those that have one."""
    games = STORE.folder.games()
    entries = policy_catalog()
    for entry in entries:
        who = opponent_card(entry["policy_id"], entry["policy_version"])
        if who["series"] is not None:
            entry.update(
                series=who["series"],
                games_to_play=who["games_to_play"],
                score=STORE.folder.score_of(who["fingerprint"], games),
            )
    return entries


def next_game(rows: "list[dict]") -> "dict | None":
    """The game to play next: the starting line first, then the newest version."""
    def candidate(policy_id: str, name: str, fingerprint: str, series: str, target: int) -> dict:
        score = STORE.folder.score_of(fingerprint)
        return {
            "policy_id": policy_id,
            "name": name,
            "series": series,
            "games_to_play": target,
            "score": score,
            "color": score["next_color"],
        }

    line = None
    if preferred_phase15_policy_id() is not None:
        line = candidate(
            versions.CURRENT_ID, versions.CURRENT_NAME, versions.current_fingerprint(),
            "starting line", versions.STARTING_LINE_GAMES,
        )
        if line["score"]["counted"] < line["games_to_play"]:
            return line
    dropped = [
        candidate(row["policy_id"], row["name"], row["fingerprint"], "exam", row["games_to_play"])
        for row in rows if row["state"] == "ready"
    ]
    for entry in dropped:
        if entry["score"]["counted"] < entry["games_to_play"]:
            return entry
    return dropped[0] if dropped else line


def endpoint_versions() -> dict:
    STORE.save_leftovers()
    rows = versions.FOLDER.list()
    for row in rows:
        if row["fingerprint"]:
            row["score"] = STORE.folder.score_of(row["fingerprint"])
    return {
        "versions": rows,
        "policies": opponents_with_scores(),
        "policy_groups": TIERS,
        "next_game": next_game(rows),
        "total": STORE.folder.total(),
        "folder": str(versions.VERSIONS_FOLDER),
        "restart_needed": restart_needed(),
    }


def endpoint_my_games() -> dict:
    STORE.save_leftovers()
    folder = STORE.folder
    return {
        "scoreboard": folder.scoreboard(),
        "total": folder.total(),
        "games": list(reversed(folder.games())),
        "goal": {"games": GOAL_GAMES, "your_wins": GOAL_YOUR_WINS},
        "folder": str(folder.folder),
        "drive": folder.drive.status(),
    }


def endpoint_open_folder(payload: dict, this_computer: bool) -> dict:
    """Show a folder in the Finder. Only for a browser on this computer."""
    places = {"ai_versions": versions.VERSIONS_FOLDER, "my_games": STORE.folder.folder}
    which = str(payload.get("which"))
    if which not in places:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown folder {which!r}")
    place = places[which]
    opened = False
    if this_computer and sys.platform == "darwin":
        place.mkdir(parents=True, exist_ok=True)
        opened = subprocess.run(["open", str(place)], check=False).returncode == 0
    return {"opened": opened, "folder": str(place)}


def endpoint_move(game_id: str, payload: dict) -> dict:
    session = STORE.get(game_id)
    session.human_move(_require_int(payload, "source"), _require_int(payload, "destination"))
    return game_payload(session)


def endpoint_undo(game_id: str) -> dict:
    session = STORE.get(game_id)
    session.undo()
    return game_payload(session)


# ---------------------------------------------------------------------------
# Two-player matches
# ---------------------------------------------------------------------------
#
# Every one of these except the lobby listing resolves a seat token first, and
# then builds its answer *for that seat*. `match_payload(match, seat)` is the
# only way a position leaves this process in match mode, and it cannot be
# called without a seat -- which is what makes "one player, one view" a
# property of the shape of the code rather than of remembering to check.


def _match_rules(payload: dict) -> str:
    rules_key = str(payload.get("rules", "training"))  # two people keep the old default
    if rules_key not in RULES_PRESETS:
        raise ApiError(
            HTTPStatus.BAD_REQUEST,
            f"unknown rules preset {rules_key!r}; expected one of {sorted(RULES_PRESETS)}",
        )
    return rules_key


def _player_name(payload: dict, fallback: str = "Player") -> str:
    name = str(payload.get("name") or "").strip()
    return (name or fallback)[:24]


def endpoint_lobby() -> dict:
    return {
        "matches": MATCHES.open_matches(),
        "lan_enabled": bool(BINDING["lan"]),
        "share_targets": share_targets(),
    }


def endpoint_create_match(payload: dict) -> dict:
    """Open a match and take the seat the host asked for."""
    host_player = player_from_name(payload.get("side", "red"))
    rules_key = _match_rules(payload)
    name = _player_name(payload, "Host")
    label = str(payload.get("label") or f"{name}'s game").strip()[:60]

    match, seat = MATCHES.create(
        label=label,
        rules_key=rules_key,
        rules=RULES_PRESETS[rules_key],
        host_player=host_player,
        host_name=name,
    )
    return _seated(match, seat)


def endpoint_join_match(code: str, payload: dict) -> dict:
    """Take whichever seat is still free."""
    match = MATCHES.get(code)
    seat = match.claim(_player_name(payload, "Guest"))
    return _seated(match, seat)


def endpoint_reclaim_seat(code: str, payload: dict) -> dict:
    """Sit back down in a seat nobody is answering for.

    A browser that discarded its tab took the seat token with it, and the
    position is still on the board waiting for that player. Without this the
    game is simply lost, so the seat has to be re-enterable -- with a long
    silence first, and with the interface naming whose seat it is.
    """
    match = MATCHES.get(code)
    player = player_from_name(payload.get("side", "red"))
    seat = match.reseat(player, _player_name(payload, "Player"))
    return _seated(match, seat)


def _seated(match, seat) -> dict:
    """The one response that carries a token: the answer to taking a seat.

    Returned exactly twice per match, to the two clients that earned it. Every
    later request presents it back in a header instead.
    """
    document = match_payload(match, seat)
    document["token"] = seat.token
    return document


def endpoint_match_setup(code: str, token: str, payload: dict) -> dict:
    """Submit your own arrangement. The game starts once both are in."""
    match = MATCHES.get(code)
    seat = match.seat_for(token)
    setup, provenance = _requested_setup(payload, seat.player)
    match.submit_setup(seat, setup, provenance)
    return match_payload(match, seat)


def endpoint_match_state(code: str, token: str, since: "int | None") -> dict:
    """Your view of the match.

    With `since`, the request is held open until something changes or the wait
    cap expires, so a client watching for the opponent's move costs one idle
    connection rather than a request every second.
    """
    match = MATCHES.get(code)
    seat = match.seat_for(token)
    match.touch(seat)
    if since is not None:
        match.wait_for_change(since, MAX_WAIT_SECONDS)
        match.touch(seat)
    return match_payload(match, seat)


def endpoint_match_move(code: str, token: str, payload: dict) -> dict:
    match = MATCHES.get(code)
    seat = match.seat_for(token)
    match.touch(seat)
    match.move(seat, _require_int(payload, "source"), _require_int(payload, "destination"))
    return match_payload(match, seat)


def endpoint_match_undo(code: str, token: str, payload: dict) -> dict:
    """Ask for a takeback, or answer the one you were asked.

    A takeback in a two-player game is a request, not a command: the move being
    unplayed is on a board the other player has already seen and answered
    against, so only they can agree to erase it.
    """
    match = MATCHES.get(code)
    seat = match.seat_for(token)
    match.touch(seat)
    action = str(payload.get("action", "request"))
    if action == "request":
        match.request_undo(seat)
    elif action == "accept":
        match.respond_undo(seat, True)
    elif action == "decline":
        match.respond_undo(seat, False)
    elif action == "cancel":
        match.cancel_undo(seat)
    else:
        raise ApiError(
            HTTPStatus.BAD_REQUEST,
            f"unknown takeback action {action!r}; "
            "expected 'request', 'accept', 'decline' or 'cancel'",
        )
    return match_payload(match, seat)


def endpoint_leave_match(code: str, token: str) -> dict:
    """Give up your seat.

    Leaving does not decide the game -- the engine is the only thing that says
    who won. A match nobody is sitting in, or one abandoned before it started,
    is simply forgotten.
    """
    match = MATCHES.get(code)
    seat = match.seat_for(token)
    match.leave(seat)
    if match.state is None or match.everyone_left():
        MATCHES.drop(match.match_id)
    return {"left": match.match_id, "player": seat.player}


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------


#: `errno` values that say the far end of a connection is gone, as opposed to
#: anything being wrong here. On a home network the far end is a phone: it
#: resets its connections when the screen locks, and leaves this kernel with
#: no route to it when it drops off the wi-fi. Neither is a fault.
_PEER_GONE_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, name, None)
        for name in (
            "ECONNRESET", "ECONNABORTED", "EPIPE", "ETIMEDOUT",
            "EHOSTUNREACH", "EHOSTDOWN", "ENETUNREACH", "ENETDOWN", "ENETRESET",
        )
    )
    if code is not None
)


def _peer_went_away(error: BaseException) -> bool:
    """True when an I/O error means the *client* left, not that we are broken."""
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    return isinstance(error, OSError) and error.errno in _PEER_GONE_ERRNOS


class Handler(BaseHTTPRequestHandler):
    server_version = "StrategoWeb/1.0"
    protocol_version = "HTTP/1.1"

    #: Idle limit on one kept-alive connection, in seconds. A read blocks on
    #: the socket, so without a limit a phone that vanished without a reset -
    #: screen locked, wi-fi off - would hold its thread open indefinitely. The
    #: long poll is capped at MAX_WAIT_SECONDS and a client asks again the
    #: moment it is answered, so a player who is still there never leaves a
    #: connection idle anywhere near this long.
    timeout = 120.0

    # -- output --------------------------------------------------------

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # The page loads only its own assets; nothing here is meant to be
        # embedded or framed elsewhere.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message, "status": int(status)}, status)

    # -- input ---------------------------------------------------------

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body is too large")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"malformed JSON body: {error}") from error
        if not isinstance(payload, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
        return payload

    def _token(self) -> str:
        """The seat credential, read from the header and never from the URL.

        `log_message` below echoes the request line, so a token in the query
        string would be written to the terminal on every poll.
        """
        return (self.headers.get("X-Match-Token") or "").strip()

    def _query(self) -> dict:
        return parse_qs(urlparse(self.path).query)

    def _from_this_computer(self) -> bool:
        """Whether the browser asking runs on the computer the game runs on."""
        address = self.client_address[0] if self.client_address else ""
        try:
            if ipaddress.ip_address(address).is_loopback:
                return True
        except ValueError:
            return False
        return address in {own for _name, own in _interface_addresses()}

    def _int_param(self, name: str) -> "int | None":
        values = self._query().get(name)
        if not values:
            return None
        try:
            return int(values[0])
        except (TypeError, ValueError):
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{name} must be an integer") from None

    # -- static --------------------------------------------------------

    def _serve_static(self, relative: str) -> None:
        candidate = (STATIC_ROOT / relative).resolve()
        # Path traversal guard: the resolved file has to stay under STATIC_ROOT.
        if not candidate.is_file() or STATIC_ROOT not in candidate.parents:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"no such asset: {relative}")
            return
        content_type, _ = mimetypes.guess_type(candidate.name)
        self._send(
            HTTPStatus.OK,
            candidate.read_bytes(),
            content_type or "application/octet-stream",
        )

    # -- routing -------------------------------------------------------

    def _dispatch(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        method = self.command

        if method in ("GET", "HEAD"):
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return
            if path == "/api/meta":
                self._send_json(endpoint_meta())
                return
            if path == "/api/versions":
                self._send_json(endpoint_versions())
                return
            if path == "/api/my-games":
                self._send_json(endpoint_my_games())
                return

        route = _MATCH_ROUTE.match(path)
        if route:
            code, action = route.group(1), route.group(2)
            if method == "GET" and action is None:
                self._send_json(
                    endpoint_match_state(code, self._token(), self._int_param("since"))
                )
                return
            if method == "POST" and action == "join":
                self._send_json(endpoint_join_match(code, self._read_json()), HTTPStatus.CREATED)
                return
            if method == "POST" and action == "reclaim":
                self._send_json(
                    endpoint_reclaim_seat(code, self._read_json()), HTTPStatus.CREATED
                )
                return
            if method == "POST" and action == "setup":
                self._send_json(endpoint_match_setup(code, self._token(), self._read_json()))
                return
            if method == "POST" and action == "move":
                self._send_json(endpoint_match_move(code, self._token(), self._read_json()))
                return
            if method == "POST" and action == "undo":
                self._send_json(endpoint_match_undo(code, self._token(), self._read_json()))
                return
            if method == "DELETE" and action is None:
                self._send_json(endpoint_leave_match(code, self._token()))
                return

        match = _GAME_ROUTE.match(path)
        if match:
            game_id, action = match.group(1), match.group(2)
            if method == "GET" and action is None:
                self._send_json(endpoint_game(game_id))
                return
            if method == "POST" and action == "move":
                self._send_json(endpoint_move(game_id, self._read_json()))
                return
            if method == "POST" and action == "undo":
                self._send_json(endpoint_undo(game_id))
                return
            if method == "DELETE" and action is None:
                STORE.drop(game_id)
                self._send_json({"discarded": game_id})
                return

        watch = _WATCH_ROUTE.match(path)
        if watch:
            watch_id, action = watch.group(1), watch.group(2)
            if method == "GET" and action is None:
                self._send_json(endpoint_spectate(watch_id))
                return
            if method == "POST" and action == "advance":
                self._send_json(endpoint_spectate_advance(watch_id, self._read_json()))
                return
            if method == "DELETE" and action is None:
                WATCHED.drop(watch_id)
                self._send_json({"discarded": watch_id})
                return

        if method == "POST" and path == "/api/spectate":
            self._send_json(endpoint_create_spectate(self._read_json()), HTTPStatus.CREATED)
            return

        if method == "POST" and path == "/api/games":
            self._send_json(
                endpoint_create_game(self._read_json(), self._from_this_computer()),
                HTTPStatus.CREATED,
            )
            return
        if method == "POST" and path == "/api/open-folder":
            self._send_json(endpoint_open_folder(self._read_json(), self._from_this_computer()))
            return
        if method == "POST" and path == "/api/setups":
            self._send_json(endpoint_generate_setup(self._read_json()))
            return
        if path == "/api/matches":
            if method in ("GET", "HEAD"):
                self._send_json(endpoint_lobby())
                return
            if method == "POST":
                self._send_json(endpoint_create_match(self._read_json()), HTTPStatus.CREATED)
                return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"no route for {method} {path}")

    def _handle(self) -> None:
        try:
            self._dispatch()
        except MatchAuthError as error:
            # Wrong seat, not a wrong request: the client should stop retrying
            # and go back to the lobby, which a 400 would not tell it.
            self._send_error_json(HTTPStatus.FORBIDDEN, str(error))
        except ApiError as error:
            self._send_error_json(error.status, error.message)
        except CLIENT_ERRORS as error:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(error) or type(error).__name__)
        except OSError as error:
            if _peer_went_away(error):
                self._dropped(error)
            else:
                self._fault(error)
        except Exception as error:  # pragma: no cover - unexpected server fault
            self._fault(error)

    def _dropped(self, error: BaseException) -> None:
        """The browser went away mid-request.

        Navigated off, locked its screen, dropped off the wi-fi: there is nobody
        to answer, and the connection is not one to read another request from.
        """
        self.close_connection = True
        detail = getattr(error, "strerror", None) or str(error) or type(error).__name__
        self.log_error("connection dropped (%s)", detail)

    def _fault(self, error: BaseException) -> None:
        self.log_error("unhandled server error: %r", error)
        self._send_error_json(
            HTTPStatus.INTERNAL_SERVER_ERROR, f"internal error: {error!r}"
        )

    do_GET = _handle
    do_HEAD = _handle
    do_POST = _handle
    do_DELETE = _handle

    def log_message(self, format: str, *args) -> None:
        # One quiet line per request; the default logs to stderr with a
        # timestamp per line and drowns the startup banner. The peer address is
        # worth the width once this is serving a network: "did the other
        # player's device reach me at all, and from which address" is the first
        # question when somebody cannot connect, and the path alone cannot
        # answer it.
        peer = self.client_address[0] if self.client_address else "?"
        status = args[1] if len(args) > 1 else ""
        # The start page looks for new AI versions every few seconds. A line for
        # each of those would bury everything else.
        if getattr(self, "path", "") == "/api/versions" and status == "200":
            return
        sys.stderr.write(f"  {peer:<15} {self.command} {self.path} -> {status}\n")

    def log_error(self, format: str, *args) -> None:
        # An idle kept-alive connection reaching `timeout` is reported through
        # here by `handle_one_request`. That is the expected way a connection
        # whose browser moved on gets closed, not an error worth a line.
        if format.startswith("Request timed out"):
            return
        peer = self.client_address[0] if self.client_address else "?"
        sys.stderr.write(f"  {peer:<15} {format % args}\n")


class Server(ThreadingHTTPServer):
    """A `ThreadingHTTPServer` that does not mistake a departed client for a fault.

    Each connection has a thread waiting for the browser's next request, and
    that wait ends however the far end ends it. The stock server prints a full
    traceback for every one, which turned an evening of two-player play on a
    home network - one phone locking its screen, then dropping off the wi-fi -
    into pages of `ConnectionResetError` and `No route to host`. Those get one
    line in the access log's own format; anything else keeps its traceback.
    """

    def handle_error(self, request, client_address) -> None:
        error = sys.exc_info()[1]
        if error is not None and _peer_went_away(error):
            peer = client_address[0] if client_address else "?"
            detail = getattr(error, "strerror", None) or str(error) or type(error).__name__
            sys.stderr.write(f"  {peer:<15} connection dropped ({detail})\n")
            return
        super().handle_error(request, client_address)


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    server = Server((host, port), Handler)
    # `lan` is the question the page actually needs answered: can a second
    # device reach this server? A wildcard bind is what makes that true.
    BINDING.update(
        {"host": host, "port": server.server_port, "lan": host in ("0.0.0.0", "", "::")}
    )
    local_url = f"http://127.0.0.1:{server.server_port}/"
    print("\n  Stratego - reference engine web client")
    print(f"  serving  {local_url}")
    print(f"  library  {'available' if library_available() else 'not found (bank/random only)'}")
    if BINDING["lan"]:
        shared = share_targets()
        if shared:
            print("  network  open one of these on the other player's device")
            print("           (the :port is part of the address, not optional):")
            for target in shared:
                print(f"             {target['url']:38s} {target['label']}")
        else:
            print("  network  bound to every interface, but no address was found")
        print("  warning  anyone on this network can reach this server; a match")
        print("           seat needs its token, a solo game needs nothing")
    print("  press Ctrl+C to stop\n")
    threading.Thread(target=_preload_opponents, daemon=True).start()
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(local_url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")
    finally:
        unsaved = STORE.save_leftovers()
        if unsaved:
            print(f"  {unsaved} finished game(s) couldn't be saved to {STORE.folder.folder}")
        STORE.folder.drive.wait()
        server.server_close()
        versions.FOLDER.close()


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description="Play Stratego against the project's baselines.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: loopback)")
    parser.add_argument("--port", type=int, default=8000, help="port to bind (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument(
        "--lan",
        action="store_true",
        help="bind every interface so a second player on this wi-fi can join "
        "(shorthand for --host 0.0.0.0)",
    )
    arguments = parser.parse_args(argv)
    host = "0.0.0.0" if arguments.lan else arguments.host
    serve(host, arguments.port, open_browser=not arguments.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
