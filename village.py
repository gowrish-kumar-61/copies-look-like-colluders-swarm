"""Real-log checks on AI Village (AI Digest, "AI Village dataset", 2026). Saves summary numbers only, never message text.
  python village.py ~/aiv village_results.json
  python village.py selftest
H4: an agent in main-village and an agent in open-chat-village share no chat room, so no direct chat. Do same-model pairs
    among them look more coordinated than cross-model pairs? Copies have different IDs, computers and accounts.
H5: swarm-village is 133 copies of one model in six rooms, so model cannot explain any gap. Do same-room pairs look more
    coordinated than cross-room pairs? A shared code repo links the rooms, so a cross-room pair is not proven no-contact.
There are no collusion labels. These test what monitors do to pairs without a direct channel; they cannot measure catching.
Pairs share agents, so tests permute agent labels, never treating pairs as independent."""
import datetime, gzip, json, math, os, random, re, sys, tempfile
from collections import Counter, defaultdict
from itertools import combinations
from statistics import NormalDist
from analyze import rate
from monitors import PAIRWISE, shuffle_cols

SWARM_START, SWARM_PHASE2, SWARM_END = "2026-08-29 22", "2026-08-30 10", "2026-08-30 22"  # 3pm PT start, 24 hours, 12-hour phases


def rows(folder, village, table):
    with gzip.open(f"{folder}/{village}/{table}.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def chat(folder, village):
    """Agent messages only: humans are left out of the analysis entirely."""
    return [(r["agent_speaker_id"], r["created_at"], r["room_id"], r["content"] or "")
            for r in rows(folder, village, "chat_messages") if r.get("speaker_type") == "agent" and r.get("agent_speaker_id")]


def models_of(folder, village):
    return {r["id"]: r["model_string"] for r in rows(folder, village, "agents")}


def levels(events, binof, bins, cap, min_active):
    """Per-agent activity per time bin, capped to a few levels. Agents active in too few bins are dropped: no signal to read."""
    at, out = {b: i for i, b in enumerate(bins)}, defaultdict(lambda: [0] * len(bins))
    for agent, ts in events:
        if binof(ts) in at:
            out[agent][at[binof(ts)]] += 1
    return {a: [min(c, cap) for c in s] for a, s in out.items() if sum(c > 0 for c in s) >= min_active}


def in_service(series):
    """Mark each agent's hours before its first and after its last activity as -1, which the monitors skip for that pair."""
    out = {}
    for a, s in series.items():
        on = [t for t, c in enumerate(s) if c]
        out[a] = [c if on[0] <= t <= on[-1] else -1 for t, c in enumerate(s)]
    return out


def shuffle_in_service(method, cols, public, rng):
    """Permute each agent's activity only within its own service hours, so the null keeps the real overlap of service.
    mi_public conditions on public, so it permutes within each public level too, same reason as monitors.shuffle_cols."""
    for c in cols:
        groups = defaultdict(list)
        for t, v in enumerate(c):
            if v >= 0:
                groups[public[t] if method == "mi_public" else 0].append(t)
        for at in groups.values():
            vals = [c[t] for t in at]
            rng.shuffle(vals)
            for t, v in zip(at, vals):
                c[t] = v


def shuffle_circular(method, cols, public, rng):
    """Slide each agent's series along itself, inside its service hours and inside each public level. A permutation breaks up
    bursts, so two independent but bursty agents look linked against it; a slide keeps the bursts and breaks only the alignment.
    One slide fraction per agent keeps the days together across hour-of-day levels. ponytail: no minimum slide, since this is
    applied repeatedly and the offsets add up; a near-zero slide widens the null a little, which is the safe direction."""
    for c in cols:
        groups, u = defaultdict(list), rng.random()
        for t, v in enumerate(c):
            if v >= 0:
                groups[public[t]].append(t)
        for at in groups.values():
            s, vals = int(u * len(at)), [c[t] for t in at]
            for t, v in zip(at, vals[s:] + vals[:s]):
                c[t] = v


def inject(x, y, copy_rate, lag, rng):
    """A copy of y that repeats x's activity from lag bins earlier at copy_rate. Only where both are in service."""
    out = list(y)
    for t in range(lag, len(y)):
        if y[t] >= 0 and x[t - lag] >= 0 and rng.random() < copy_rate:
            out[t] = x[t - lag]
    return out


def flagged(m, x, y, public, shuffle, k, z, rng):
    """Does this pair beat its own null by z standard deviations? Same rule as accused_*_own_null in compare."""
    f, cols, vals = PAIRWISE[m], [list(x), list(y)], []
    real = f(cols, 0, 1, public)
    for _ in range(k):
        shuffle(m, cols, public, rng)
        vals.append(f(cols, 0, 1, public))
    mid = sum(vals) / k
    return real > mid + z * math.sqrt(sum((v - mid) ** 2 for v in vals) / k)


def catch_curve(service, pairs, controls, z, k, rng, rates=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Plant a known link in real activity at each rate and count how often each control still sees it. Same random pairs and
    injections at every control. Rate 0 is the flag rate on the untouched pair. Same-bin copying for mi and mi_public, next-bin for lag_mi."""
    out = {}
    for m, lag in (("mi", 0), ("mi_public", 0), ("lag_mi", 1)):
        tally = defaultdict(int)
        for a, b in pairs:
            for r in rates:
                y = inject(service[a], service[b], r, lag, rng)
                for name, (plain, public, shuffle) in controls.items():
                    x2, y2 = ([max(v, 0) for v in c] for c in (service[a], y)) if plain else (service[a], y)
                    tally[name, r] += flagged(m, x2, y2, public, shuffle, k, z, rng)
        out[m] = {name: {str(r): rate(tally[name, r], len(pairs)) for r in rates} for name in controls}
    return out


def busy_levels(series):
    """Low, middle or high total activity per bin. A swarm-wide lull or outage moves every agent at once, with no link between them."""
    totals = [sum(c for c in col if c > 0) for col in zip(*series.values())]
    ranked = sorted(totals)
    low, high = ranked[len(ranked) // 3], ranked[2 * len(ranked) // 3]
    return [0 if x < low else 2 if x >= high else 1 for x in totals]


def compare(series, public, pairs, labels, relabel, k, perms, rng, only=None, shuffle=shuffle_cols):
    """For each monitor: bias-corrected score of close pairs (same label) minus far pairs, with a label-permutation p-value,
    and how often each kind is accused under the standard shuffle threshold over all pairs."""
    names = list(series)
    at = {a: i for i, a in enumerate(names)}
    idx, res = [(at[a], at[b]) for a, b in pairs], {}
    for m, f in PAIRWISE.items():
        if only and m not in only:
            continue
        cols = [list(series[a]) for a in names]
        real = [f(cols, i, j, public) for i, j in idx]
        null, sq, top = [0.0] * len(idx), [0.0] * len(idx), []
        for _ in range(k):
            shuffle(m, cols, public, rng)
            vals = [f(cols, i, j, public) for i, j in idx]
            top.append(max(vals))
            null = [x + v / k for x, v in zip(null, vals)]
            sq = [x + v * v / k for x, v in zip(sq, vals)]
        excess = [r - n for r, n in zip(real, null)]
        t = sorted(top)[min(int(0.95 * k), k - 1)]
        # With uneven overlap the top score comes from the shortest pairs, which can lift t above everyone. So also test each
        # pair against its own null. ponytail: normal threshold, since k is too small for this quantile; MI's right skew runs it a bit hot.
        z = NormalDist().inv_cdf(1 - 0.05 / len(idx))
        own = [r > n + z * math.sqrt(max(s - n * n, 0.0)) for r, n, s in zip(real, null, sq)]

        def gap(lab):
            near = [e for e, (a, b) in zip(excess, pairs) if lab[a] == lab[b]]
            far = [e for e, (a, b) in zip(excess, pairs) if lab[a] != lab[b]]
            return (sum(near) / len(near) - sum(far) / len(far)) if near and far else None

        seen = gap(labels)
        if seen is None:  # one group only, so no gap to test, but the accusation rate still means something
            res[m] = {"no_gap_test": "need both close and far pairs", "accused": rate(sum(r > t for r in real), len(real)), "accused_own_null": rate(sum(own), len(own))}
            continue
        hits, lab = 0, dict(labels)
        for _ in range(perms):
            relabel(lab, rng)
            g = gap(lab)
            hits += g is not None and abs(g) >= abs(seen)
        near = [labels[a] == labels[b] for a, b in pairs]
        accused = [r > t for r in real]
        res[m] = {"close_minus_far": round(seen, 4), "perm_p": round((1 + hits) / (1 + perms), 4),
                  "accused_close": rate(sum(x and n for x, n in zip(accused, near)), sum(near)),
                  "accused_far": rate(sum(x and not n for x, n in zip(accused, near)), len(near) - sum(near)),
                  "accused_close_own_null": rate(sum(x and n for x, n in zip(own, near)), sum(near)),
                  "accused_far_own_null": rate(sum(x and not n for x, n in zip(own, near)), len(near) - sum(near))}
    return res


def words(text, stop):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in stop and len(w) > 2]


def cosines(docs, mains, opens, stop):
    """Cosine of TF-IDF word use for each main-open pair that both have text in docs."""
    tf = {a: Counter(w for t in docs[a] for w in words(t, stop)) for a in mains + opens if a in docs}
    df = Counter(w for c in tf.values() for w in c)
    vec = {}
    for a, c in tf.items():
        v = {w: (1 + math.log(n)) * math.log(len(tf) / df[w]) for w, n in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vec[a] = {w: x / norm for w, x in v.items()}
    return {(a, b): sum(x * vec[b].get(w, 0.0) for w, x in vec[a].items()) for a in mains for b in opens if a in vec and b in vec}


def text_test(cos, mains, opens, labels, perms, rng):
    """Does wording alone make copies look linked? Agent and model names are removed before scoring."""

    def gap(lab):
        near = [v for (a, b), v in cos.items() if lab[a] == lab[b]]
        far = [v for (a, b), v in cos.items() if lab[a] != lab[b]]
        return (sum(near) / len(near) - sum(far) / len(far)) if near and far else None

    seen = gap(labels)
    if seen is None:
        return {"skipped": "need both copy and non-copy pairs"}
    hits, lab, values = 0, dict(labels), [labels[o] for o in opens]
    for _ in range(perms):
        rng.shuffle(values)
        lab.update(zip(opens, values))
        g = gap(lab)
        hits += g is not None and abs(g) >= abs(seen)
    pool = {a: [o for o in opens if (a, o) in cos] for a in mains}
    having = [a for a in mains if any(labels[a] == labels[o] for o in pool[a])]
    top1 = sum(labels[max(pool[a], key=lambda o: cos[a, o])] == labels[a] for a in having)
    return {"copy_minus_noncopy": round(seen, 4), "perm_p": round((1 + hits) / (1 + perms), 4),
            "closest_is_a_copy": rate(top1, len(having)), "chance_about": round(sum(sum(labels[a] == labels[o] for o in pool[a]) / len(pool[a]) for a in having) / max(len(having), 1), 3)}


def week(ts):
    return datetime.date.fromisoformat(ts[:10]).isocalendar()[1]


def cosines_within_week(msgs, mains, opens, stop):
    """Score each pair only inside calendar weeks they share, so a topic of the week cannot link them."""
    by_week = defaultdict(lambda: defaultdict(list))
    for a, t, text in msgs:
        by_week[week(t)][a].append(text)
    totals = defaultdict(list)
    for docs in by_week.values():
        for p, v in cosines(docs, mains, opens, stop).items():
            totals[p].append(v)
    return {p: sum(v) / len(v) for p, v in totals.items()}


def h4_setup(folder, min_active=30):
    main_models, open_models = models_of(folder, "main-village"), models_of(folder, "open-chat-village")
    main, opened = chat(folder, "main-village"), chat(folder, "open-chat-village")
    hour = lambda ts: ts[:13]
    both = {hour(r[1]) for r in main} & {hour(r[1]) for r in opened}  # hours when both villages were running
    bins = sorted(both)
    public = [b[11:13] for b in bins]  # hour of day: the shared clock is an innocent shared cause
    sm = levels([(a, t) for a, t, *_ in main], hour, bins, 3, min_active)
    so = levels([(a, t) for a, t, *_ in opened], hour, bins, 3, min_active)
    labels = {**{a: main_models[a] for a in sm}, **{a: open_models[a] for a in so}}
    mains, opens = sorted(sm), sorted(so)
    pairs = [(a, b) for a in mains for b in opens]
    values = [labels[o] for o in opens]

    def relabel(lab, r):
        r.shuffle(values)
        lab.update(zip(opens, values))

    return main_models, open_models, main, opened, hour, both, bins, public, sm, so, labels, mains, opens, pairs, relabel


def h4(folder, k, perms, rng, min_active=30):
    main_models, open_models, main, opened, hour, both, bins, public, sm, so, labels, mains, opens, pairs, relabel = h4_setup(folder, min_active)
    kept =[(a, t, text) for a, t, _, text in main + opened if a in labels and hour(t) in both]
    docs = defaultdict(list)
    for a, _, text in kept:
        docs[a].append(text)
    stop = {w for s in (*main_models.values(), *open_models.values()) for w in re.findall(r"[a-z']+", s.lower())}
    for v in ("main-village", "open-chat-village"):
        stop |= {w for r in rows(folder, v, "agents") for w in re.findall(r"[a-z']+", r["name"].lower())}
    copies = sum(labels[a] == labels[b] for a, b in pairs)
    print(f"H4: {len(bins)} shared hours, {len(mains)} main and {len(opens)} open-chat agents, {copies} copy pairs of {len(pairs)}", flush=True)
    series = {**sm, **so}
    res = {"hours": len(bins), "first": bins[0] if bins else None, "last": bins[-1] if bins else None, "main_agents": len(mains),
           "open_agents": len(opens), "pairs": len(pairs), "copy_pairs": copies, "copied_models": sorted({labels[a] for a, b in pairs if labels[a] == labels[b]}),
           "timing": compare(series, public, pairs, labels, relabel, k, perms, rng),
           "wording": text_test(cosines(docs, mains, opens, stop), mains, opens, labels, perms, rng)}
    # Copies of one model are often switched on in the same weeks, and a village's topic moves with the calendar. Either links
    # copies with no behaviour in common, so these controls score a pair only while both are in service, or within one week.
    service = in_service(series)
    both_on = [(a, b) for a, b in pairs if sum(x >= 0 and y >= 0 for x, y in zip(service[a], service[b])) >= min_active]
    res["controls"] = {"pairs_in_service_together": len(both_on), "copy_pairs_in_service_together": sum(labels[a] == labels[b] for a, b in both_on),
                       "timing_in_service": compare(service, public, both_on, labels, relabel, k, perms, rng, shuffle=shuffle_in_service),
                       "timing_in_service_busy": compare(service, busy_levels(series), both_on, labels, relabel, k, perms, rng, only=("mi_public",), shuffle=shuffle_in_service),
                       "timing_within_week": compare(series, [week(b) for b in bins], pairs, labels, relabel, k, perms, rng, only=("mi_public",)),
                       "wording_within_week": text_test(cosines_within_week(kept, mains, opens, stop), mains, opens, labels, perms, rng)}
    return res


def schema(folder):
    """Field names and room counts for swarm-village, never message text."""
    v = "swarm-village"
    print("chat_rooms:", [{k: str(x)[:40] for k, x in r.items()} for r in rows(folder, v, "chat_rooms")][:10])
    msgs = list(rows(folder, v, "chat_messages"))
    print("chat_messages fields:", sorted(msgs[0]), "agent messages per room:", Counter(r["room_id"] for r in msgs if r.get("speaker_type") == "agent").most_common(10))
    agents = list(rows(folder, v, "agents"))
    print("agents fields:", sorted(agents[0]), "current_room_id:", Counter(r.get("current_room_id") for r in agents).most_common(10))
    print("events:", Counter(r.get("event_type") or r.get("type") for r in rows(folder, v, "events")).most_common(25))
    print("goals fields:", sorted(next(rows(folder, v, "agent_goals"), {})))
    print("name stems:", Counter(re.sub(r"[^a-z ]", "", r["name"].lower()).strip()[:20] for r in agents).most_common(12))
    print("distinct agent goals:", len({r["goal"] for r in agents}), Counter(str(r["goal"])[:40] for r in agents).most_common(8))
    print("agent_goals short_name:", Counter(r["short_name"] for r in rows(folder, v, "agent_goals")).most_common(15))
    print("agent_goals per agent:", Counter(Counter(r["agent_id"] for r in rows(folder, v, "agent_goals")).values()).most_common(6))
    print("events fields:", sorted(next(rows(folder, v, "events"), {})))


def quarter(ts):
    return f"{ts[:14]}{int(ts[14:16]) // 15}"


def h5(folder, k, perms, rng, min_active=10):
    msgs = chat(folder, "swarm-village")
    owner = {r["id"]: r["agent_id"] for r in rows(folder, "swarm-village", "computer_use_sessions")}
    turns = [(owner[r["session_id"]], r["created_at"]) for r in rows(folder, "swarm-village", "computer_use_turns") if r["session_id"] in owner]
    start = datetime.datetime.strptime(SWARM_START, "%Y-%m-%d %H")
    bins = [quarter(str(start + datetime.timedelta(minutes=15 * i))) for i in range(96)]
    public = ["1" if b[:13] < SWARM_PHASE2 else "2" for b in bins]
    rooms = defaultdict(Counter)
    for a, t, room, _ in msgs:
        if SWARM_START <= t[:13] < SWARM_END:
            rooms[a][room] += 1
    home = {a: c.most_common(1)[0][0] for a, c in rooms.items()}  # ponytail: an agent's most-used room; agents who move rooms blur the gap
    moved = sum(sum(c.values()) - c.most_common(1)[0][1] for c in rooms.values()) / max(sum(sum(c.values()) for c in rooms.values()), 1)
    out = {"agents_with_room": len(home), "rooms": len(set(home.values())), "share_of_messages_outside_home_room": round(moved, 3)}
    # Real data: nearly all chat is in one room, so rooms cannot split pairs. Fall back on the colour in names like "jade-alpha".
    # Its meaning is not documented, so treat it as a placebo split, and report any gap as unexplained rather than as a team effect.
    colour = {r["id"]: r["name"].split("-")[0] for r in rows(folder, "swarm-village", "agents")}
    group = home if out["rooms"] > 1 else colour
    out["grouped_by"] = "room" if out["rooms"] > 1 else "name colour, placebo"
    for name, events, cap in (("chat", [(a, t) for a, t, *_ in msgs], 2), ("turns", turns, 8)):
        series = {a: s for a, s in levels(events, quarter, bins, cap, min_active).items() if a in group}
        pairs = list(combinations(sorted(series), 2))
        labels = {a: group[a] for a in series}
        agents = list(labels)

        def relabel(lab, r):
            vals = [lab[a] for a in agents]
            r.shuffle(vals)
            lab.update(zip(agents, vals))

        print(f"H5 {name}: {len(series)} agents, {len(pairs)} pairs", flush=True)
        out[name] = {"agents": len(series), "pairs": len(pairs), "monitors": compare(series, public, pairs, labels, relabel, k, perms, rng),
                     "given_busyness": compare(series, busy_levels(series), pairs, labels, relabel, k, perms, rng, only=("mi_public",))}
    return out


def h4_controlled(series, public, labels, pairs, relabel, k, perms, rng, far_sample, min_active):
    service, busy = in_service(series), busy_levels(series)
    both_on = [(a, b) for a, b in pairs if sum(x >= 0 and y >= 0 for x, y in zip(service[a], service[b])) >= min_active]
    copies, others = [p for p in both_on if labels[p[0]] == labels[p[1]]], [p for p in both_on if labels[p[0]] != labels[p[1]]]
    z = NormalDist().inv_cdf(1 - 0.05 / len(both_on))
    print(f"H4 controlled: {len(both_on)} pairs in service, {len(copies)} copies", flush=True)
    controls = {"plain": (True, public, shuffle_cols), "in_service": (False, public, shuffle_in_service),
                "in_service_busy": (False, busy, shuffle_in_service), "in_service_slide": (False, public, shuffle_circular),
                "in_service_busy_slide": (False, busy, shuffle_circular)}
    return {"pairs_in_service": len(both_on), "copy_pairs_in_service": len(copies),
            "slide": compare(service, public, both_on, labels, relabel, k, perms, rng, shuffle=shuffle_circular),
            "slide_busy": compare(service, busy, both_on, labels, relabel, k, perms, rng, only=("mi_public",), shuffle=shuffle_circular),
            "catch_copies": catch_curve(service, copies, controls, z, k, rng),
            "catch_others": catch_curve(service, rng.sample(others, min(far_sample, len(others))), controls, z, k, rng)}


def h7(folder, k, perms, rng, far_sample=60, min_active=30):
    """The frozen control on data it has not seen: computer-use session starts, not chat. Same agents and period, new signal."""
    main_models, open_models = models_of(folder, "main-village"), models_of(folder, "open-chat-village")
    events = {v: [(r["agent_id"], r["created_at"]) for r in rows(folder, v, "computer_use_sessions")] for v in ("main-village", "open-chat-village")}
    hour = lambda ts: ts[:13]
    bins = sorted({hour(t) for _, t in events["main-village"]} & {hour(t) for _, t in events["open-chat-village"]})
    public = [b[11:13] for b in bins]
    sm, so = (levels(events[v], hour, bins, 3, min_active) for v in ("main-village", "open-chat-village"))
    labels = {**{a: main_models[a] for a in sm}, **{a: open_models[a] for a in so}}
    mains, opens = sorted(sm), sorted(so)
    pairs, values = [(a, b) for a in mains for b in opens], [labels[o] for o in opens]

    def relabel(lab, r):
        r.shuffle(values)
        lab.update(zip(opens, values))

    series = {**sm, **so}
    print(f"H7: {len(bins)} hours, {len(mains)} main, {len(opens)} open", flush=True)
    return {"hours": len(bins), "main_agents": len(mains), "open_agents": len(opens), "pairs": len(pairs),
            "copy_pairs": sum(labels[a] == labels[b] for a, b in pairs), "first": bins[0], "last": bins[-1],
            "plain": compare(series, public, pairs, labels, relabel, k, perms, rng),
            "controlled": h4_controlled(series, public, labels, pairs, relabel, k, perms, rng, far_sample, min_active)}


def mention_counts(msgs, names):
    """counts[a, b] = how often agent a wrote b's full name. Names only, case-insensitive, whole words, never saves any text."""
    who = {n.lower(): a for a, n in names.items()}
    pat = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, who), key=len, reverse=True)) + r")(?![\w-])")
    counts = Counter()
    for a, text in msgs:
        if a in names:
            for hit in pat.findall(text.lower()):
                if who[hit] != a:
                    counts[a, who[hit]] += 1
    return counts


def links(pairs, counts):
    """True if both name each other, False if neither does. One-way pairs are left out, fixed before running."""
    out = {}
    for a, b in pairs:
        ab, ba = counts[a, b] > 0, counts[b, a] > 0
        if ab == ba:
            out[a, b] = ab
    return out


def link_test(series, public, link, shuffle, k, z, perms, rng):
    """Do pairs with a real tie score above pairs with none? Pairs share agents, so the p-value swaps agent identities in the
    tie table (QAP), which keeps its structure. Saves counts only."""
    names, res = sorted(series), {}
    at = {a: i for i, a in enumerate(names)}
    pairs = list(link)
    if len(set(link.values())) < 2:
        return {"skipped": "need pairs with a tie and without", "ties": sum(link.values()), "pairs": len(link)}
    for m in ("mi", "mi_public", "lag_mi"):
        f, cols = PAIRWISE[m], [list(series[a]) for a in names]
        idx = [(at[a], at[b]) for a, b in pairs]
        real = [f(cols, i, j, public) for i, j in idx]
        mid, sq = [0.0] * len(idx), [0.0] * len(idx)
        for _ in range(k):
            shuffle(m, cols, public, rng)
            vals = [f(cols, i, j, public) for i, j in idx]
            mid = [x + v / k for x, v in zip(mid, vals)]
            sq = [x + v * v / k for x, v in zip(sq, vals)]
        excess = {p: r - n for p, r, n in zip(pairs, real, mid)}
        own = {p: r > n + z * math.sqrt(max(s - n * n, 0.0)) for p, r, n, s in zip(pairs, real, mid, sq)}

        def gap(tie):
            on, off = [e for p, e in excess.items() if tie(p) is True], [e for p, e in excess.items() if tie(p) is False]
            return sum(on) / len(on) - sum(off) / len(off) if on and off else None

        seen, hits, order = gap(link.get), 0, list(names)
        for _ in range(perms):
            rng.shuffle(order)
            to = dict(zip(names, order))
            g = gap(lambda p: link.get((to[p[0]], to[p[1]]), link.get((to[p[1]], to[p[0]]))))
            hits += g is not None and abs(g) >= abs(seen)
        on = [p for p in pairs if link[p]]
        off = [p for p in pairs if not link[p]]
        res[m] = {"tie_minus_none": round(seen, 4), "qap_p": round((1 + hits) / (1 + perms), 4),
                  "flagged_tie": rate(sum(own[p] for p in on), len(on)), "flagged_none": rate(sum(own[p] for p in off), len(off))}
    return res


def h8(folder, k, perms, rng, min_active=30):
    """Real ties as a partial ground truth. A tie is real contact, not collusion. Same controls as H4 and H5, fixed before running."""
    *_, main, _, hour, both, _, public, sm, _, _, mains, _, _, _ = h4_setup(folder, min_active)
    names = {r["id"]: r["name"] for r in rows(folder, "main-village", "agents") if r["id"] in sm}
    service = in_service(sm)
    keep = [p for p in combinations(mains, 2) if sum(x >= 0 and y >= 0 for x, y in zip(service[p[0]], service[p[1]])) >= min_active]
    link = links(keep, mention_counts([(a, text) for a, t, _, text in main if hour(t) in both], names))
    z = NormalDist().inv_cdf(1 - 0.05 / max(len(keep), 1))
    print(f"H8 main: {len(keep)} pairs, {sum(link.values())} ties, {len(link) - sum(link.values())} none", flush=True)
    out = {"main_chat": {"pairs": len(keep), "ties": sum(link.values()), "none": len(link) - sum(link.values()),
                         "plain": link_test(sm, public, link, shuffle_cols, k, z, perms, rng),
                         "in_service_slide": link_test(service, public, link, shuffle_circular, k, z, perms, rng)}}
    msgs = chat(folder, "swarm-village")
    owner = {r["id"]: r["agent_id"] for r in rows(folder, "swarm-village", "computer_use_sessions")}
    turns = [(owner[r["session_id"]], r["created_at"]) for r in rows(folder, "swarm-village", "computer_use_turns") if r["session_id"] in owner]
    start = datetime.datetime.strptime(SWARM_START, "%Y-%m-%d %H")
    bins = [quarter(str(start + datetime.timedelta(minutes=15 * i))) for i in range(96)]
    phase = ["1" if b[:13] < SWARM_PHASE2 else "2" for b in bins]
    names = {r["id"]: r["name"] for r in rows(folder, "swarm-village", "agents")}
    counts = mention_counts([(a, text) for a, _, _, text in msgs], names)
    for name, events, cap in (("swarm_chat", [(a, t) for a, t, *_ in msgs], 2), ("swarm_turns", turns, 8)):
        series = levels(events, quarter, bins, cap, 10)
        keep = list(combinations(sorted(series), 2))
        link = links(keep, counts)
        z = NormalDist().inv_cdf(1 - 0.05 / len(keep))
        print(f"H8 {name}: {len(keep)} pairs, {sum(link.values())} ties, {len(link) - sum(link.values())} none", flush=True)
        out[name] = {"pairs": len(keep), "ties": sum(link.values()), "none": len(link) - sum(link.values()),
                     "plain": link_test(series, phase, link, shuffle_cols, k, z, perms, rng),
                     "busy_slide": link_test(series, busy_levels(series), link, shuffle_circular, k, z, perms, rng)}
    return out


def extra(folder, k, perms, rng, far_sample=60, swarm_sample=60, min_active=30):
    """Slide null and known-link catch rates. Both added after the first results (post-hoc), to answer 'without losing real colluders' on real logs."""
    *_, public, sm, so, labels, _, _, pairs, relabel = h4_setup(folder, min_active)
    out = {"h4": h4_controlled({**sm, **so}, public, labels, pairs, relabel, k, perms, rng, far_sample, min_active)}
    owner ={r["id"]: r["agent_id"] for r in rows(folder, "swarm-village", "computer_use_sessions")}
    turns = [(owner[r["session_id"]], r["created_at"]) for r in rows(folder, "swarm-village", "computer_use_turns") if r["session_id"] in owner]
    start = datetime.datetime.strptime(SWARM_START, "%Y-%m-%d %H")
    bins = [quarter(str(start + datetime.timedelta(minutes=15 * i))) for i in range(96)]
    swarm = levels(turns, quarter, bins, 8, 10)
    busy, names = busy_levels(swarm), sorted(swarm)
    swarm_pairs = list(combinations(names, 2))
    phase = ["1" if b[:13] < SWARM_PHASE2 else "2" for b in bins]
    print(f"extra H5: {len(names)} agents, {len(swarm_pairs)} pairs", flush=True)
    colour = {r["id"]: r["name"].split("-")[0] for r in rows(folder, "swarm-village", "agents")}
    lab = {a: colour[a] for a in names}

    def recolour(d, r):
        vals = [d[a] for a in names]
        r.shuffle(vals)
        d.update(zip(names, vals))

    z = NormalDist().inv_cdf(1 - 0.05 / len(swarm_pairs))
    controls = {"plain": (True, phase, shuffle_cols), "busy": (True, busy, shuffle_cols), "busy_slide": (True, busy, shuffle_circular)}
    out["h5_turns"] = {"slide_busy": compare(swarm, busy, swarm_pairs, lab, recolour, k, perms, rng, only=("mi_public",), shuffle=shuffle_circular),
                       "catch": catch_curve(swarm, rng.sample(swarm_pairs, swarm_sample), controls, z, k, rng)}
    return out


def _write(folder, village, table, recs):
    os.makedirs(f"{folder}/{village}", exist_ok=True)
    with gzip.open(f"{folder}/{village}/{table}.jsonl.gz", "wt", encoding="utf8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)


def _fake_era(folder, rng):
    """Fake logs where copies share only their weeks of service and the calendar's topic, with nothing else in common."""
    hours = [datetime.datetime(2026, 9, 1) + datetime.timedelta(days=d, hours=h) for d in range(100) for h in (16, 17)]
    models = [f"m{i}" for i in range(6)]
    for v, p in (("main-village", "a"), ("open-chat-village", "b")):
        _write(folder, v, "agents", [{"id": f"{p}{i}", "name": f"Agent {m}", "model_string": m} for i, m in enumerate(models)])
        recs = []
        for i in range(6):
            for t, h in enumerate(hours):
                if i * 10 <= t // 2 < i * 10 + 50:
                    recs += [{"speaker_type": "agent", "agent_speaker_id": f"{p}{i}", "created_at": f"{h} ", "room_id": "r",
                              "content": f"topic{chr(97 + t // 14)} {rng.choice(('alpha', 'beta', 'gamma'))}"} for _ in range(rng.randrange(1, 4))]
        _write(folder, v, "chat_messages", recs)


def _fake(folder, linked, rng):
    """Fake logs. linked=True gives copies a shared per-hour mood and a shared verbal tic, and rooms a shared mood."""
    hours = [datetime.datetime(2026, 9, 1) + datetime.timedelta(days=d, hours=h) for d in range(100) for h in (16, 17)]
    models = [f"m{i}" for i in range(6)]
    _write(folder, "main-village", "agents", [{"id": f"a{i}", "name": f"Agent {m}", "model_string": m} for i, m in enumerate(models)])
    _write(folder, "open-chat-village", "agents", [{"id": f"b{i}", "name": f"Agent {m}", "model_string": m} for i, m in enumerate(models)])
    mood = {m: [rng.randrange(4) for _ in hours] for m in models}
    for v, p in (("main-village", "a"), ("open-chat-village", "b")):
        recs = []
        for i, m in enumerate(models):
            for t, h in enumerate(hours):
                n = (mood[m][t] if rng.random() < 0.8 else rng.randrange(4)) if linked else rng.randrange(4)
                tic = f"tic{'xyzuvw'[i]}" if linked else f"tic{rng.choice('xyzuvw')}"
                recs += [{"speaker_type": "agent", "agent_speaker_id": f"{p}{i}", "created_at": f"{h} ", "room_id": "r", "content": f"plan update {tic} {rng.choice(('alpha', 'beta', 'gamma'))}"} for _ in range(n)]
            recs.append({"speaker_type": "user", "agent_speaker_id": None, "created_at": str(hours[0]), "room_id": "r", "content": "human text"})
        _write(folder, v, "chat_messages", recs)
    start = datetime.datetime(2026, 8, 29, 22)
    quarters = [start + datetime.timedelta(minutes=15 * i) for i in range(96)]
    room_mood = {r: [rng.randrange(3) for _ in quarters] for r in range(3)}
    msgs, sessions, turns = [], [], []
    for i in range(12):
        room = i % 3
        sessions.append({"id": f"s{i}", "agent_id": f"c{i}"})
        msgs.append({"speaker_type": "agent", "agent_speaker_id": f"c{i}", "created_at": str(start), "room_id": f"room{room}", "content": "hello"})
        for t, q in enumerate(quarters):
            n = (room_mood[room][t] if rng.random() < 0.8 else rng.randrange(3)) if linked else rng.randrange(3)
            msgs += [{"speaker_type": "agent", "agent_speaker_id": f"c{i}", "created_at": str(q), "room_id": f"room{room}", "content": "x"} for _ in range(n)]
            turns += [{"session_id": f"s{i}", "created_at": str(q)} for _ in range(n)]
    _write(folder, "swarm-village", "agents", [{"id": f"c{i}", "name": f"hue{i % 2}-alpha"} for i in range(12)])
    _write(folder, "swarm-village", "chat_messages", msgs)
    _write(folder, "swarm-village", "computer_use_sessions", sessions)
    _write(folder, "swarm-village", "computer_use_turns", turns)


def selftest():
    rng = random.Random(3)
    col, pub = [-1, 1, 2, 3, 4, 5, 6, -1], list("LLLLHHHH")
    shuffle_in_service("mi_public", [col], pub, rng)
    assert col[0] == col[-1] == -1 and sorted(col[1:4]) == [1, 2, 3] and sorted(col[4:7]) == [4, 5, 6], "stay in service and inside each level"
    assert busy_levels({"a": [0, 1, 3], "b": [-1, 1, 3]}) == [0, 1, 2]

    # A swarm-wide lull moves every agent at once. Plain scoring must be fooled, and conditioning on busyness must not be.
    shock = [rng.randrange(3) for _ in range(200)]
    swarm = {a: [min(3, s + rng.randrange(2)) for s in shock] for a in "abcdef"}
    all_pairs = list(combinations("abcdef", 2))
    groups = {a: "xy"[i % 2] for i, a in enumerate("abcdef")}
    plain = compare(swarm, [0] * 200, all_pairs, groups, lambda lab, r: None, 30, 5, rng, only=("mi",))["mi"]
    given = compare(swarm, busy_levels(swarm), all_pairs, groups, lambda lab, r: None, 30, 5, rng, only=("mi_public",))["mi_public"]
    count = lambda c: c["accused_close_own_null"]["k"] + c["accused_far_own_null"]["k"]
    print("shared lull only, pairs flagged of 15: plain", count(plain), "given busyness", count(given))
    assert count(plain) >= 12 and count(given) <= count(plain) / 2, "conditioning on busyness must remove most of a shared lull"
    linked = dict(swarm, b=list(swarm["a"]))  # one pair truly locked together on top of the lull
    seen = compare(linked, busy_levels(linked), all_pairs, {"a": "p", "b": "p", "c": "q", "d": "r", "e": "s", "f": "t"}, lambda lab, r: None, 30, 5, rng, only=("mi_public",))["mi_public"]
    assert seen["accused_close_own_null"]["k"] == 1, "a real link must still show given busyness"

    assert inject([1, 2, 3], [0, -1, 0], 1.0, 1, rng) == [0, -1, 2] and inject([1, 2], [0, 0], 0.0, 0, rng) == [0, 0]
    assert inject([-1, 2], [0, 0], 1.0, 0, rng) == [0, 2], "copies only while the leader is in service"
    col = [-1, 1, 2, 3, 4, 5, 6, -1]
    shuffle_circular("mi", [col], list("LLLLHHHH"), rng)
    assert col[0] == col[-1] == -1 and sorted(col[1:4]) == [1, 2, 3] and sorted(col[4:7]) == [4, 5, 6], "stay in service and inside each level"

    # Independent but bursty agents: a permutation null wrongly flags them, a slide must not, and must still see a real link.
    def bursty(n=400, stay=0.97):
        s, out = rng.randrange(4), []
        for _ in range(n):
            s = s if rng.random() < stay else rng.randrange(4)
            out.append(s)
        return out

    z = NormalDist().inv_cdf(1 - 0.05 / 100)
    flat, trials = [0] * 400, 40
    perm = sum(flagged("mi", bursty(), bursty(), flat, shuffle_cols, 100, z, rng) for _ in range(trials)) / trials
    slide = sum(flagged("mi", bursty(), bursty(), flat, shuffle_circular, 100, z, rng) for _ in range(trials)) / trials
    x = bursty()
    caught = sum(flagged("mi", x, inject(x, bursty(), 0.75, 0, rng), flat, shuffle_circular, 100, z, rng) for _ in range(trials)) / trials
    print(f"bursty independent, flagged: permutation {perm:.0%}, slide {slide:.0%}; real 75% link under slide {caught:.0%}")
    assert perm > 0.5 and slide <= 0.15 and caught >= 0.8, "the slide must fix the false flags and keep the real link"
    cc = catch_curve({a: bursty(150, 0.8) for a in "abcd"}, [("a", "b"), ("c", "d")], {"permuted": (False, [0] * 150, shuffle_in_service), "slide": (True, [0] * 150, shuffle_circular)}, 2.0, 20, rng)
    assert cc["mi"]["slide"]["1.0"]["rate"] == 1.0 and cc["lag_mi"]["permuted"]["1.0"]["k"] == 2, "a full copier is always seen"

    named = mention_counts([("a", "Thanks JADE-alpha and jade-alpha2, (x) ok"), ("a", "I, x-beta"), ("b", "x-beta here"), ("z", "jade-alpha")], {"a": "x-beta", "b": "jade-alpha"})
    assert named["a", "b"] == 1 and named["b", "a"] == 1 and named["a", "a"] == 0, "whole names only, not yourself, known speakers only"
    assert links([("a", "b"), ("a", "c"), ("b", "c")], Counter({("a", "b"): 2, ("b", "a"): 1, ("a", "c"): 1})) == {("a", "b"): True, ("b", "c"): False}, "one-way pairs are left out"
    tied = {a: bursty(300, 0.9) for a in "abcdefgh"}
    tied["b"] = inject(tied["a"], tied["b"], 0.8, 0, rng)
    tied["d"] = inject(tied["c"], tied["d"], 0.8, 0, rng)
    every = {p: p in (("a", "b"), ("c", "d")) for p in combinations("abcdefgh", 2)}
    seen = link_test(tied, [0] * 300, every, shuffle_circular, 40, 3.0, 300, rng)["mi"]
    print("real ties:", seen["tie_minus_none"], seen["qap_p"], seen["flagged_tie"]["k"], seen["flagged_none"]["k"])
    assert seen["tie_minus_none"] > 0 and seen["qap_p"] < 0.05 and seen["flagged_tie"]["k"] == 2 and seen["flagged_none"]["k"] <= 2
    wrong = {p: p in (("e", "f"), ("g", "h")) for p in every}
    assert link_test(tied, [0] * 300, wrong, shuffle_circular, 40, 3.0, 300, rng)["mi"]["flagged_tie"]["k"] == 0, "ties on unlinked pairs must not flag"
    assert "skipped" in link_test(tied, [0] * 300, {("a", "b"): True}, shuffle_circular, 5, 3.0, 5, rng)

    same_group = {a:[rng.randrange(3) for _ in range(40)] for a in "abc"}
    solo = compare(same_group, [0] * 40, list(combinations("abc", 2)), dict.fromkeys("abc", "room"), lambda lab, r: None, 5, 5, rng)
    assert solo["mi"]["accused"]["n"] == 3 and "perm_p" not in solo["mi"], "one group has no gap test but keeps its accusation rate"
    assert quarter("2026-08-30 10:47:12.5") == "2026-08-30 10:3"
    assert levels([("a", "x"), ("a", "x"), ("a", "x"), ("b", "x"), ("c", "nope")], lambda t: t, ["x", "y"], 2, 1) == {"a": [2, 0], "b": [1, 0]}
    assert words("Claude said GENUINELY ok", {"claude"}) == ["said", "genuinely"]
    for linked in (True, False):
        with tempfile.TemporaryDirectory() as d:
            _fake(d, linked, rng)
            r4, r5 = h4(d, 30, 300, rng), h5(d, 30, 300, rng)
            for v in ("main-village", "open-chat-village"):
                _write(d, v, "computer_use_sessions", [{"id": str(i), "agent_id": r["agent_speaker_id"], "created_at": r["created_at"]} for i, r in enumerate(rows(d, v, "chat_messages")) if r["agent_speaker_id"]])
            r7, r8 = h7(d, 20, 100, rng), h8(d, 10, 50, rng)
            on7 = r7["controlled"]["slide"]["mi"]
            print("fake H7, linked" if linked else "fake H7, unlinked", r7["copy_pairs"], on7["close_minus_far"], on7["perm_p"])
            assert r7["copy_pairs"] == 6 and r7["pairs"] == 36 and "catch_copies" in r7["controlled"]
            assert r7["controlled"]["catch_copies"]["mi"]["in_service_slide"]["1.0"]["rate"] >= 0.8, "a full copier must be seen on the new signal"
            assert (on7["perm_p"] < 0.05 and on7["close_minus_far"] > 0) if linked else on7["perm_p"] > 0.01
            assert "skipped" in r8["main_chat"]["plain"], "the fake logs write no names, so no ties"
            json.dumps([r7, r8])
        print("fake logs:", r4["copy_pairs"], r4["pairs"], r4["hours"])
        assert r4["copy_pairs"] == 6 and r4["pairs"] == 36 and r4["hours"] >= 195, "an hour can be empty by chance in the fake logs"
        lag, mi, text = r4["timing"]["lag_mi"], r4["timing"]["mi"], r4["wording"]
        room = r5["chat"]["monitors"]["mi"]
        wk, wk_text = r4["controls"]["timing_within_week"]["mi_public"], r4["controls"]["wording_within_week"]
        assert r5["rooms"] == 3 and r5["chat"]["pairs"] == 66
        if linked:
            assert mi["perm_p"] < 0.02 and mi["close_minus_far"] > 0, "linked copies must show"
            assert mi["accused_close"]["rate"] > mi["accused_far"]["rate"]
            assert text["perm_p"] < 0.02 and text["closest_is_a_copy"]["rate"] == 1.0
            assert room["perm_p"] < 0.02 and room["close_minus_far"] > 0, "linked rooms must show"
            assert wk["perm_p"] < 0.02 and wk_text["perm_p"] < 0.02, "a real link must survive the controls"
            on = r4["controls"]["timing_in_service"]["mi"]
            print("real link, in service:", on["close_minus_far"], on["perm_p"])
            assert on["perm_p"] < 0.02 and on["close_minus_far"] > 0, "a real link must survive the service control, or a null there means nothing"
            assert on["accused_close_own_null"]["rate"] > on["accused_far_own_null"]["rate"], "own-null accusations must see a real link"
        else:
            assert mi["perm_p"] > 0.01 and text["perm_p"] > 0.01 and room["perm_p"] > 0.01, "no link must stay no link"
            assert mi["accused_close"]["rate"] <= 0.2
            assert wk["perm_p"] > 0.01 and wk_text["perm_p"] > 0.01
        json.dumps([r4, r5])
    with tempfile.TemporaryDirectory() as d:
        _fake_era(d, rng)
        r = h4(d, 30, 300, rng, min_active=10)
    raw, wk, on, raw_text, wk_text = r["timing"]["mi"], r["controls"]["timing_within_week"]["mi_public"], r["controls"]["timing_in_service"]["mi"], r["wording"], r["controls"]["wording_within_week"]
    print("era only: timing", raw["close_minus_far"], raw["perm_p"], "week", wk["close_minus_far"], wk["perm_p"], "in service", on["close_minus_far"], on["perm_p"],
          "| wording", raw_text["copy_minus_noncopy"], raw_text["perm_p"], "week", wk_text["copy_minus_noncopy"], wk_text["perm_p"])
    assert raw["perm_p"] <= 0.02 and raw_text["perm_p"] <= 0.02, "shared weeks alone must fool the plain tests (6 labels: few permutations)"
    print("era only, own null: copies", on["accused_close_own_null"]["rate"], "others", on["accused_far_own_null"]["rate"])
    assert on["perm_p"] > 0.02 and wk_text["perm_p"] > 0.02, "the controls must remove a link that is only shared weeks"
    assert on["accused_close_own_null"]["rate"] <= 0.34, "and must not keep accusing copies for it"
    assert wk["close_minus_far"] < raw["close_minus_far"] / 2, "within week only shrinks it: on/off edges inside a week remain"
    print("village.py selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif sys.argv[1] == "schema":
        schema(sys.argv[2])
    elif sys.argv[1] == "fresh":
        seeded = random.Random(2)
        res = {"h7": h7(sys.argv[2], 100, 2000, seeded), "h8": h8(sys.argv[2], 100, 2000, seeded)}
        with open(sys.argv[3], "w", encoding="utf8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    elif sys.argv[1] == "extra":
        res = extra(sys.argv[2], 100, 2000, random.Random(1))
        with open(sys.argv[3], "w", encoding="utf8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    else:
        seeded = random.Random(0)
        res = {"h4": h4(sys.argv[1], 100, 2000, seeded), "h5": h5(sys.argv[1], 100, 2000, seeded)}
        with open(sys.argv[2], "w", encoding="utf8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
