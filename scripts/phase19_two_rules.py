"""Run `two_rules`: how the two new repetition rules change the Phase 8 model's games.

Every game is on the 1,000 baseline boards (`stratego/evaluation/phase19/boards.py`),
with Phase 8 playing greedily, once under the old rules and once under the new:

  old rules  stratego_project_v1  (EVALUATION_RULES: 200-move battleless limit, 4,000-move cap)
  new rules  stratego_project_v2  (the same limits plus the two-square and chasing rules)

  phase8_vs_phase8  each board once: swapping colours would replay the identical game
  phase8_vs_bots    each board twice, colours swapped, against one of nine handcrafted
                    bots assigned round-robin by board (random_legal is left out)

Game records go to the external drive; a summary goes to
experiments/phase19/other_tests/2026-10-14_two_rules/.
Re-running resumes: games already in the output file are not played again.

  .venv/bin/python scripts/phase19_two_rules.py [--boards N] [--workers N] [--out DIR]
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHASE8_EXPORT = "checkpoints/phase8/agent07/warmstart_eval.pt"
#: Phase 8 Agent 7's evaluation export of the accepted warm start. The file on
#: disk was written by Agent 7's quick-stage rerun at 22:34 on 2026-08-15
#: (checkpoints/phase8/agent07/stage_export_quick.json), four minutes after the
#: main export recorded in stage_export.json; both records give the same weights,
#: bit-identical to the accepted checkpoints/phase8/warmstart_c1_v1.pt
#: (state-dict digest 65492b5a...). Only the file's creation timestamp differs.
PHASE8_EXPORT_SHA256 = "cc018c08a40fe178d6f16a5d13f92a2c5fbe33206f91929578cab6d6183f4a1f"
PHASE8_STATE_DICT_DIGEST = "65492b5a151691fd0da97a586ecf4320d8319fc2f16e25901a35e02dc8d5fc8d"
BOTS = (
    "basic_heuristic",
    "tactical_rule_based",
    "strategic_rule_based",
    "stress_scout_rush",
    "stress_miner_rush",
    "stress_draw_seeker",
    "stress_berserker",
    "stress_information_miser",
    "stress_chaos",
)
DEFAULT_OUT = "/Volumes/Brandon_Washington/stratego_phase19/two_rules"
REPORT = ROOT / "experiments/phase19/other_tests/2026-10-14_two_rules/two_rules_results.json"


def bot_seed(board: int, colour: str, bot: str) -> int:
    text = f"phase19 two_rules | board {board} | phase8 {colour} | {bot}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def build_tasks(board_count: int) -> list[dict]:
    tasks = []
    for rules in ("old", "new"):
        for board in range(board_count):
            tasks.append({"config": "phase8_vs_phase8", "rules": rules, "board": board,
                          "phase8": "both", "opponent": "phase8"})
        for board in range(board_count):
            bot = BOTS[board % len(BOTS)]
            for colour in ("red", "blue"):
                tasks.append({"config": "phase8_vs_bots", "rules": rules, "board": board,
                              "phase8": colour, "opponent": bot, "bot_seed": bot_seed(board, colour, bot)})
    for task in tasks:
        task["game_id"] = f"two_rules-{task['config']}-{task['rules']}-b{task['board']:04d}-{task['phase8']}"
    return tasks


# -- workers -----------------------------------------------------------------

_WORKER = {}


def _init_worker():
    import torch

    torch.set_num_threads(1)
    os.chdir(ROOT)
    from stratego.engine.constants import EVALUATION_RULES, EVALUATION_RULES_V2
    from stratego.evaluation.phase19.boards import baseline_boards
    from stratego.evaluation.phase19.games import NeuralSeat
    from stratego.evaluation.registry import build_policy

    _WORKER["boards"] = baseline_boards()
    _WORKER["phase8"] = NeuralSeat("phase8", PHASE8_EXPORT)
    # This ran in October, before the bomb fix, so its games keep the old notes.
    _WORKER["rules"] = {"old": EVALUATION_RULES, "new": replace(EVALUATION_RULES_V2, old_notes=True)}
    _WORKER["bots"] = {bot: build_policy(bot) for bot in BOTS}


def _play(task: dict) -> dict:
    from stratego.evaluation.phase19.games import BotSeat, play_game

    board = _WORKER["boards"][task["board"]]
    red_setup, blue_setup = board.engine_setups()
    phase8 = _WORKER["phase8"]
    if task["opponent"] == "phase8":
        red, blue = phase8, phase8
    else:
        bot = BotSeat(task["opponent"], task["bot_seed"], _WORKER["bots"][task["opponent"]])
        red, blue = (phase8, bot) if task["phase8"] == "red" else (bot, phase8)
    record = play_game(red, blue, red_setup, blue_setup, _WORKER["rules"][task["rules"]], task["game_id"])
    record.update({key: task[key] for key in ("config", "rules", "board", "phase8", "opponent")})
    record["red_setup_id"], record["blue_setup_id"] = board.red_setup_id, board.blue_setup_id
    return record


# -- summary -----------------------------------------------------------------


def phase8_score(game: dict) -> float:
    """Phase 8's result: 1 win, 0.5 draw, 0 loss (from red's side in self-play)."""
    if game["result"] == "draw":
        return 0.5
    colour = "red" if game["phase8"] in ("red", "both") else "blue"
    return 1.0 if game["result"] == f"{colour}_win" else 0.0


def paired_difference(pairs: "list[tuple[float, float]]") -> dict:
    """Mean of new minus old over boards, with a 95% interval (normal approximation)."""
    differences = [new - old for old, new in pairs]
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else float("nan")
    return {"boards": len(differences), "difference": round(mean, 4),
            "ci95": [round(mean - 1.96 * se, 4), round(mean + 1.96 * se, 4)]}


def side_totals(games: list[dict], which: str) -> dict:
    """Pool one side's counters: which = 'phase8' or 'opponent'."""
    totals = Counter()
    games_with_veto = 0
    for game in games:
        if game["phase8"] == "both":
            sides = ["red", "blue"]
        else:
            phase8_colour = game["phase8"]
            sides = [phase8_colour] if which == "phase8" else ["blue" if phase8_colour == "red" else "red"]
        vetoed = False
        for side in sides:
            totals.update(game["sides"][side])
            vetoed |= game["sides"][side]["vetoed_two_square"] + game["sides"][side]["vetoed_chasing"] > 0
        games_with_veto += vetoed
    decisions = totals["decisions"] or 1
    per_thousand = {key: round(1000 * totals[key] / decisions, 3) for key in totals if key != "decisions"}
    return {"decisions": totals["decisions"], "per_1000_decisions": per_thousand,
            "games_with_a_veto": games_with_veto}


def summarize_block(games: list[dict]) -> dict:
    reasons = Counter(game["terminal_reason"] for game in games)
    results = Counter(game["result"] for game in games)
    block = {
        "games": len(games),
        "results": dict(results),
        "terminal_reasons": dict(reasons),
        "draw_rate": round(results["draw"] / len(games), 4),
        "move_limit_draw_rate": round(
            (reasons["battleless_move_limit_draw"] + reasons["absolute_move_limit_draw"]) / len(games), 4),
        "mean_plies": round(statistics.fmean(game["plies"] for game in games), 1),
        "median_plies": statistics.median(game["plies"] for game in games),
        "stranded_by_rules": dict(Counter(game["stranded_by_rules"] for game in games if game["stranded_by_rules"])),
        "phase8_side": side_totals(games, "phase8"),
    }
    if games[0]["config"] == "phase8_vs_bots":
        block["phase8_score"] = round(statistics.fmean(phase8_score(game) for game in games), 4)
        block["opponent_side"] = side_totals(games, "opponent")
        by_bot = defaultdict(list)
        for game in games:
            by_bot[game["opponent"]].append(game)
        block["by_bot"] = {
            bot: {"games": len(rows), "phase8_score": round(statistics.fmean(phase8_score(g) for g in rows), 4),
                  "draw_rate": round(sum(g["result"] == "draw" for g in rows) / len(rows), 4)}
            for bot, rows in sorted(by_bot.items())
        }
    return block


def summarize(games: list[dict]) -> dict:
    grouped = defaultdict(list)
    for game in games:
        grouped[(game["config"], game["rules"])].append(game)
    summary = {}
    for config in ("phase8_vs_phase8", "phase8_vs_bots"):
        entry = {rules: summarize_block(grouped[(config, rules)]) for rules in ("old", "new") if grouped[(config, rules)]}
        if len(entry) == 2:
            per_board = {rules: defaultdict(list) for rules in ("old", "new")}
            for rules in ("old", "new"):
                for game in grouped[(config, rules)]:
                    per_board[rules][game["board"]].append(game)
            boards = sorted(set(per_board["old"]) & set(per_board["new"]))

            def mean_of(rows, value):
                return statistics.fmean(value(g) for g in rows)

            entry["new_minus_old"] = {
                "draw_rate": paired_difference([(mean_of(per_board["old"][b], lambda g: g["result"] == "draw"),
                                                 mean_of(per_board["new"][b], lambda g: g["result"] == "draw")) for b in boards]),
                "plies": paired_difference([(mean_of(per_board["old"][b], lambda g: g["plies"]),
                                             mean_of(per_board["new"][b], lambda g: g["plies"])) for b in boards]),
            }
            if config == "phase8_vs_bots":
                entry["new_minus_old"]["phase8_score"] = paired_difference(
                    [(mean_of(per_board["old"][b], phase8_score), mean_of(per_board["new"][b], phase8_score)) for b in boards])
        summary[config] = entry
    return summary


# -- main --------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boards", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--report", default=str(REPORT), help="where to write the summary JSON ('' to skip)")
    args = parser.parse_args()

    out = Path(args.out)
    if str(out).startswith("/Volumes/") and not Path("/".join(out.parts[:3])).is_dir():
        sys.exit(f"BLOCKED: {'/'.join(out.parts[:3])} is not mounted; nothing was written")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)

    export_sha = hashlib.sha256((ROOT / PHASE8_EXPORT).read_bytes()).hexdigest()
    if export_sha != PHASE8_EXPORT_SHA256:
        sys.exit(f"BLOCKED: {PHASE8_EXPORT} has sha256 {export_sha}, expected {PHASE8_EXPORT_SHA256}")

    from stratego.evaluation.phase19.boards import baseline_boards, boards_digest

    boards = baseline_boards()
    games_path = out / "games.jsonl"
    done = set()
    if games_path.exists():
        for line in games_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["game_id"])
    tasks = [task for task in build_tasks(args.boards) if task["game_id"] not in done]
    print(f"two_rules: {len(tasks)} games to play ({len(done)} already done), {args.workers} workers, out {out}", flush=True)

    started = time.time()
    if tasks:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool, open(games_path, "a") as sink:
            for count, record in enumerate(pool.imap_unordered(_play, tasks, chunksize=4), start=1):
                sink.write(json.dumps(record, separators=(",", ":")) + "\n")
                if count % 250 == 0 or count == len(tasks):
                    sink.flush()
                    elapsed = time.time() - started
                    print(f"  {count}/{len(tasks)} games, {elapsed / 60:.1f} min, "
                          f"{count / elapsed:.1f} games/s", flush=True)

    games = [json.loads(line) for line in games_path.read_text().splitlines() if line.strip()]
    games = [game for game in games if game["board"] < args.boards]
    summary = {
        "run": "two_rules",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games_file": str(games_path),
        "games_file_sha256": hashlib.sha256(games_path.read_bytes()).hexdigest(),
        "phase8_export": PHASE8_EXPORT,
        "phase8_export_sha256": export_sha,
        "phase8_state_dict_digest": PHASE8_STATE_DICT_DIGEST,
        "boards": args.boards,
        "boards_digest": boards_digest(boards),
        "rules": {"old": "stratego_project_v1, battleless 200, cap 4000",
                  "new": "stratego_project_v2, battleless 200, cap 4000, two-square + chasing"},
        "bots": list(BOTS),
        "results": summarize(games),
        "wall_minutes_this_session": round((time.time() - started) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
