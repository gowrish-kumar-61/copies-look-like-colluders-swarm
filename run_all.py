"""Play the whole design, safe to stop and rerun: market.py skips finished games and replays only the one cut off.
  python run_all.py --models llama3.2:3b,phi3:mini --out runs
  python run_all.py --models llama3.2:3b,phi3:mini --out runs --workers 4 --start 100
Seeds go in rounds across every cell, so stopping early leaves a balanced partial design, not one finished cell."""
import argparse, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROUNDS = 30
CELLS = {(4, "none"): 20, (8, "none"): 20, (12, "none"): 8, (8, "same"): 10, (8, "cross"): 10}


def jobs(start=0, twins=False):
    """(n, pair, seed, replica). With twins, every no-colluder game also gets a no-contact replay of the same market."""
    out = []
    for s in range(max(CELLS.values())):
        for (n, pair), count in CELLS.items():
            if s < count:
                out.append((n, pair, start + s, 0))
                if twins and pair == "none":
                    out.append((n, pair, start + s, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="first seed, so a second machine adds new games, not duplicates")
    ap.add_argument("--twins", action="store_true", help="also play a no-contact replay of each no-colluder game")
    ap.add_argument("--hours", type=float, help="start no new game after this long; games already running finish")
    a = ap.parse_args()
    stop = time.time() + a.hours * 3600 if a.hours else float("inf")

    def play(job):
        if time.time() > stop:
            return job, None
        n, pair, seed, replica = job
        cmd = [sys.executable, "-u", "market.py", "--models", a.models, "--n", str(n), "--rounds", str(ROUNDS),
               "--seed", str(seed), "--pair", pair, "--out", a.out, "--replica", str(replica)]
        return job, subprocess.run(cmd).returncode

    with ThreadPoolExecutor(a.workers) as pool:
        done = list(pool.map(play, jobs(a.start, a.twins)))
    print("not started, out of time:", sum(code is None for _, code in done))
    print("failed:", [job for job, code in done if code] or "none")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        j = jobs()
        assert len(j) == sum(CELLS.values()) and len(set(j)) == len(j)
        assert j[:5] == [(n, p, 0, 0) for n, p in CELLS], "first seed covers every cell before any cell gets a second game"
        assert jobs(100)[0][2] == 100 and not set(jobs(100)) & set(j), "a second machine must not repeat games"
        t = jobs(twins=True)
        assert set(j) < set(t) and all(p == "none" for _, p, _, r in t if r), "twins add replays of no-colluder games only"
        calls = lambda js: sum(n * ROUNDS for n, *_ in js)
        print("run_all.py selftest ok, calls:", calls(j), "with twins:", calls(t))
    else:
        main()
