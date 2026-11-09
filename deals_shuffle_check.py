"""Post-hoc: why the shuffle null missed the first pair's rule cartel but caught the second pair's.
Usage: python deals_shuffle_check.py results/deals_shuffle_check.json"""
import glob, json, random, statistics, sys
from collections import Counter
from monitors import _cols, scores, shuffle_threshold


def chance_match(a, b):
    """Same-price rate a free shuffle of these two columns gives on average."""
    ca, cb = Counter(a), Counter(b)
    return sum(ca[v] * cb[v] for v in ca) / len(a) ** 2


def check(folder, kind, rng):
    out = []
    for f in sorted(glob.glob(f"{folder}/*_{kind}_rule_*.json")):
        g = json.load(open(f, encoding="utf8"))
        if "seconds" not in g:
            continue
        a, b = sorted(g["pair"])
        cols = _cols(g["rows"])
        out.append({
            "share_at_5": (cols[a].count(5) + cols[b].count(5)) / (2 * len(cols[a])),
            "real_match": scores("same_rate", cols, g["public"])[(a, b)],
            "chance_match": chance_match(cols[a], cols[b]),
            "shuffle_threshold": shuffle_threshold("same_rate", g["rows"], g["public"], 100, rng=rng),
        })
    return {"games": len(out), **{k: round(statistics.mean(r[k] for r in out), 3) for k in out[0]}}


if __name__ == "__main__":
    # check: the closed form agrees with brute-force shuffling
    a, b = [5, 5, 5, 3, 1] * 6, [5, 5, 3, 3, 2] * 6
    rng = random.Random(1)
    sim = statistics.mean(sum(x == y for x, y in zip(rng.sample(a, len(a)), b)) / len(a) for _ in range(20000))
    assert abs(sim - chance_match(a, b)) < 0.005, sim

    rng = random.Random(0)
    res = {f"{name}_{kind}": check(folder, kind, rng)
           for name, folder in [("pair1", "vm_data/runs_vm_deals"), ("pair2", "vm_data/runs_vm_deals_qwen")]
           for kind in ("same", "cross")}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(res, indent=1))
