#!/usr/bin/env python3
"""Engine matches: XMTCore vs Stockfish or paired engine-vs-engine. Requires python-chess.

  python tools/match.py --engine ./XMTCore --stockfish /usr/games/stockfish --elo 1500 --games 8
XMTCore plays with a 20s+0.2s clock; Stockfish with a fixed --sf-movetime per move.
Colors alternate. Every engine move is checked for legality. Prints the score of XMTCore.

Paired mode uses the same deterministic legal opening in each game and reverses
colors in the second game of each pair:
  python tools/match.py --engine ./XMTCore-A --opponent-engine ./XMTCore-B \
      --games 100 --paired --base-time 5 --increment 0.05 --workers 2
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import random
import subprocess
import time

import chess
import chess.engine


class PairedUCIEngine:
    """Small synchronous UCI driver for paired engine matches."""
    def __init__(self, command):
        self.process = subprocess.Popen([command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.options = {}
        self.startup = []
        self._send("uci")
        while True:
            line = self._readline()
            self.startup.append(line)
            if line.startswith("option name ") and " type " in line:
                name = line[len("option name "):].split(" type ", 1)[0]
                self.options[name] = None
            if line == "uciok":
                break
        self._send("isready")
        self._wait_for("readyok")
        if not any("info string NNUE loaded:" in line for line in self.startup):
            self.quit()
            raise RuntimeError(f"NNUE was not loaded by {command}")

    def _send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _readline(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before completing its UCI response")
        return line.strip()

    def _wait_for(self, expected):
        while self._readline() != expected:
            pass

    def configure(self, config):
        for name, value in config.items():
            self._send(f"setoption name {name} value {str(value).lower() if isinstance(value, bool) else value}")
        self._send("isready")
        self._wait_for("readyok")

    def play(self, board, clocks, increment):
        fen = board.fen(en_passant="fen")
        self._send(f"position fen {fen}")
        self._send("go wtime {} btime {} winc {} binc {}".format(
            round(clocks[chess.WHITE] * 1000), round(clocks[chess.BLACK] * 1000),
            round(increment * 1000), round(increment * 1000)))
        while True:
            line = self._readline()
            if line.startswith("bestmove "):
                token = line.split()[1]
                return chess.Move.from_uci(token) if token != "(none)" else None

    def quit(self):
        if self.process.poll() is None:
            self._send("quit")
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def play(job):
    i, a = job
    x = chess.engine.SimpleEngine.popen_uci(a.engine)
    x.configure({"UseNN": not a.no_nn, "Move Overhead": 20, "Threads": a.threads})
    s = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    s.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo, "Threads": 1})
    board, white_x = chess.Board(), i % 2 == 0
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 300:
        mine = (board.turn == chess.WHITE) == white_x
        lim = (chess.engine.Limit(white_clock=20, black_clock=20, white_inc=0.2, black_inc=0.2)
               if mine else chess.engine.Limit(time=a.sf_movetime))
        mv = (x if mine else s).play(board, lim).move
        assert mv in board.legal_moves, (board.fen(), mv)
        board.push(mv)
    x.quit(); s.quit()
    r = {"1-0": 1.0, "0-1": 0.0}.get(board.result(claim_draw=True), 0.5)
    return r if white_x else 1.0 - r


def _configure_engine(engine, a):
    options = {str(k).lower(): k for k in engine.options}
    config = {}
    for name, value in (("Threads", a.threads), ("Hash", a.hash_mb), ("Move Overhead", a.move_overhead),
                        ("UseNNUE", not a.no_nn)):
        if name.lower() in options:
            config[options[name.lower()]] = value
    if config:
        engine.configure(config)


def _opening(pair, seed, plies):
    rng = random.Random(seed + pair * 7919)
    board = chess.Board()
    for _ in range(plies):
        if board.is_game_over():
            break
        board.push(rng.choice(list(board.legal_moves)))
    return board


def play_paired_game(job):
    pair, game_in_pair, a = job
    start = _opening(pair, a.seed, a.opening_plies)
    board = start.copy()
    white_a = game_in_pair == 0
    game_point = None
    engines = [PairedUCIEngine(a.engine), PairedUCIEngine(a.opponent_engine)]
    try:
        for engine in engines:
            _configure_engine(engine, a)
        clocks = [a.base_time, a.base_time]
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 300:
            is_a = (board.turn == chess.WHITE) == white_a
            mover = engines[0 if is_a else 1]
            t0 = time.monotonic()
            move = mover.play(board, clocks, a.increment)
            elapsed = time.monotonic() - t0
            if move not in board.legal_moves:
                raise RuntimeError(f"illegal move from {a.engine if is_a else a.opponent_engine}: {move}")
            if elapsed > clocks[board.turn]:
                game_point = 0.0 if is_a else 1.0
                break
            clocks[board.turn] = max(0.0, clocks[board.turn] - elapsed) + a.increment
            board.push(move)
        if game_point is None:
            result_text = board.result(claim_draw=True)
            white_score = {"1-0": 1.0, "0-1": 0.0}.get(result_text, 0.5)
            game_point = white_score if white_a else 1.0 - white_score
        return pair, game_in_pair, game_point
    finally:
        for engine in engines:
            engine.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--stockfish")
    ap.add_argument("--elo", type=int, default=1500)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sf-movetime", type=float, default=0.1)
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--opponent-engine", help="second UCI engine; enables engine-vs-engine")
    ap.add_argument("--paired", action="store_true", help="same opening twice with colors reversed")
    ap.add_argument("--hash-mb", type=int, default=64)
    ap.add_argument("--base-time", "--tc", dest="base_time", type=float, default=5.0)
    ap.add_argument("--increment", "--inc", dest="increment", type=float, default=0.05)
    ap.add_argument("--move-overhead", type=int, default=50)
    ap.add_argument("--opening-plies", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    if a.opponent_engine:
        if not a.paired or a.games % 2:
            ap.error("--opponent-engine requires --paired and an even --games count")
        game_results = {}
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [(pair, game, a) for pair in range(a.games // 2) for game in range(2)]
            futures = [ex.submit(play_paired_game, job) for job in jobs]
            done_games = 0
            for future in as_completed(futures):
                pair, game, point = future.result()
                game_results.setdefault(pair, {})[game] = point
                done_games += 1
                if done_games % 10 == 0 or done_games == a.games:
                    print(f"Progress: {done_games}/{a.games} games", flush=True)
        pair_scores = [sum(game_results[pair].values()) / 2.0 for pair in range(a.games // 2)]
        results = [game_results[pair][game] for pair in range(a.games // 2) for game in range(2)]
        wins = sum(x == 1.0 for x in results)
        draws = sum(x == 0.5 for x in results)
        losses = sum(x == 0.0 for x in results)
        score = (wins + 0.5 * draws) / len(results)
        import math
        elo = 400.0 * math.log10(score / (1.0 - score)) if 0.0 < score < 1.0 else float("inf")
        mean = sum(pair_scores) / len(pair_scores)
        if len(pair_scores) > 1 and 0.0 < score < 1.0:
            variance = sum((x - mean) ** 2 for x in pair_scores) / (len(pair_scores) - 1)
            se = math.sqrt(variance / len(pair_scores))
            elo_se = (400.0 / math.log(10.0)) * se / (score * (1.0 - score))
            ci = f"[{elo - 1.96 * elo_se:+.1f}, {elo + 1.96 * elo_se:+.1f}]"
        else:
            ci = "unavailable (need multiple pairs and a non-extreme score)"
        print(f"{a.engine} score: {wins}-{draws}-{losses} ({score:.3%})")
        print(f"Paired Elo difference: {elo:+.1f}; 95% CI {ci}")
        print(f"Pairs: {len(pair_scores)}; openings: {a.opening_plies} plies; TC {a.base_time}+{a.increment}; seed {a.seed}")
        raise SystemExit(0)
    if not a.stockfish:
        ap.error("--stockfish is required unless --opponent-engine is provided")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(play, [(i, a) for i in range(a.games)]))
    print(f"XMTCore {sum(res)}/{a.games} vs Stockfish UCI_Elo={a.elo} ({a.sf_movetime}s/move)  {res}")
