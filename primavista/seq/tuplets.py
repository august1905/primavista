"""Unmarked tuplets, found by bar arithmetic.

Printed music often stops writing the "3" over triplets after the first few
bars. A reader that then writes them as plain notes makes voices longer than
their bar: six "eighths" in a 2/4 bar. This rule takes a system's tokens and,
for every voice that runs past its bar, looks for groups of three equal notes
or rests that, read as triplets, make the voice end exactly at the bar's
length. Six 16ths or 32nds beamed alone become one sextuplet (6in4); rests
before the beam count in (a tuplet's rest is mostly its first).

    toks = infer_tuplets(tokens)        # one system's LMX tokens -> the same, with tuplets
    toks, n = infer_tuplets(tokens, report=True)   # n: groups made tuplets

The bar's length comes, most certain first, from:
1. the time signature written in the system (carried to the following bars);
2. the bar itself: some of its voices end at a common length and the longer
   ones can be made to end there. A backup that lands inside the bar after a
   voice that started at the bar line says how long the reader takes the bar
   to be (a backup goes back to the bar line in this notation), so its
   length is the one tried;
3. the system: a length that 1 or 2 found in other bars of the system, or
   that a bar of the system without any three-note group shows, given to a
   bar whose voices all end at one longer length.
A system that shows none of these (all its bars full of plain eighths in
threes, no time signature) is left alone: 6/8 and 2/4 in triplets look the
same there.

A group is made a tuplet only if all three notes have the same written
value (eighth, 16th or 32nd; no dots, no tuplet yet), it starts where a
triplet of that value can start (a multiple of its own length from the bar
start), its beams split into such groups (a beam lies inside the group, or
the group inside a beam that splits into threes from its first note: four
beamed 16ths are no triplet and one more), and the voice then ends at the
bar length exactly. Among several such choices, the one with the fewest
groups that break a beam wins; a voice with no exact fit is left alone.
A backup as long as the bar goes back to the bar line even after a voice
that ran past it (a reader that misses triplets still writes the bar's own
backup, and the next voice would otherwise seem to start late and run past
the bar too). Backups after a changed voice are recomputed. Standard library
only.
"""
from fractions import Fraction as F

from .lmx import NOTE_TYPE_TO_QUARTER_MULTIPLE
from .lmx.vocabulary import ACCIDENTAL_TOKENS, NOTE_TYPE_TOKENS
from .tokens import TMOD, group_duration, note_groups, split_measures

TRIPLET_TYPES = ("eighth", "16th", "32nd")
SEXTUPLET_TYPES = ("16th", "32nd")   # six beamed alone: one 6in4 (measured on olimpic_dev: better than 3in2 twice)
SIMPLE_LENGTHS = {F(2), F(3), F(4), F(6)}    # 2/4, 3/4, 4/4 or 2/2, 3/2: meters that take triplets
_ACC = set(ACCIDENTAL_TOKENS)
_BACKUP_TYPES = [t for t in reversed(NOTE_TYPE_TOKENS) if t in NOTE_TYPE_TO_QUARTER_MULTIPLE]


def group_tokens(g):
    """A note group (tokens.note_groups) -> its tokens again."""
    if g["kind"] == "attr":
        return list(g["tokens"])
    out = list(g["prefixes"])
    for k in ("kind", "voice", "root"):
        if g[k]:
            out.append(g[k])
    return out + list(g["suffixes"])


def _before_tuplet(t):
    return (t in TMOD or t == "dot" or t in _ACC
            or t.startswith(("stem:", "staff:", "beam:", "tied:")))


def _duration_tokens(kind, d):
    """A backup/forward length -> 'backup half backup quarter' (the
    linearizer's greedy split); None if note values cannot make it up."""
    out = []
    for t in _BACKUP_TYPES:
        v = F(NOTE_TYPE_TO_QUARTER_MULTIPLE[t])
        if v <= d:
            out += [kind, t]
            d -= v
    return out if d == 0 else None


def _backup_runs(groups):
    """Each run of backups with its total length: [(first index, last + 1, length)]."""
    runs, i = [], 0
    while i < len(groups):
        if groups[i]["kind"] != "backup":
            i += 1
            continue
        j, back = i, F(0)
        while j < len(groups) and groups[j]["kind"] == "backup":
            back += group_duration(groups[j]) or F(0)
            j += 1
        runs.append((i, j, back))
        i = j
    return runs


def _lanes(groups, bar_len=None):
    """Split a bar's note groups into lanes: runs between backups.
    -> [{start, end: group index range, onsets: group index of each main
    note/rest/forward, t0, t1: start and end time}]. A backup run as long as
    bar_len goes back to the bar line."""
    lanes, cur, t = [], None, F(0)
    back_at = {i: back for i, _, back in _backup_runs(groups)}
    for i, g in enumerate(groups):
        if g["kind"] == "attr":
            continue
        d = group_duration(g) or F(0)
        if g["kind"] == "backup":
            to_bar_line = bar_len is not None and back_at.get(i) == bar_len
            t, cur = F(0) if to_bar_line else max(F(0), t - d), None
            continue
        if cur is None:
            cur = {"start": i, "onsets": [], "t0": t, "t1": t}
            lanes.append(cur)
        cur["end"] = i + 1
        if "chord" in g["prefixes"] or "grace" in g["prefixes"]:
            continue
        cur["onsets"].append(i)
        t += d
        cur["t1"] = t
    return lanes


def _beam_ids(groups, onsets):
    """Beam group id of each onset (None: not beamed), from the first beam
    token of each note (level 1; a lower-level break also splits)."""
    ids, cur, nxt = [], None, 0
    for i in onsets:
        b = next((t for t in groups[i]["suffixes"] if t in ("beam:begin", "beam:end")), None)
        if b == "beam:begin":
            cur, nxt = nxt, nxt + 1
            ids.append(cur)
        elif b == "beam:end":
            ids.append(cur if cur is not None else nxt)
            if cur is None:
                nxt += 1
            cur = None
        else:
            ids.append(cur if groups[i]["kind"] != "rest" else None)
    return ids


def _tiles(beams, b, k, cnt):
    """May onsets k..k+cnt-1 be a tuplet group as far as beam b goes? Yes if
    the beam lies inside the group, or the group lies inside the beam and
    the beam splits into such groups from its first note (a beam of four
    16ths is not a triplet and one more)."""
    members = [j for j, x in enumerate(beams) if x == b]
    if members[0] >= k and members[-1] < k + cnt:
        return True
    span = members[-1] - members[0] + 1
    return (members[0] <= k and k + cnt - 1 <= members[-1]
            and span % cnt == 0 and (k - members[0]) % cnt == 0)


def _convertible(g):
    return (g["kind"] not in ("backup", "forward", None) and g["root"] in TRIPLET_TYPES
            and not any(s in TMOD or s == "dot" for s in g["suffixes"]))


def _fit(groups, onsets, t0, length):
    """Best set of tuplet groups making a lane that starts at t0 end at
    `length`. -> list of (first onset position, count, token) or None."""
    n = len(onsets)
    durs = [group_duration(groups[i]) for i in onsets]
    if any(d is None for d in durs):
        return None
    beams = _beam_ids(groups, onsets)
    memo = {}

    def options(k, t):
        g = groups[onsets[k]]
        yield (0, None, k + 1, t + durs[k])
        if not _convertible(g):
            return
        d = durs[k]
        for cnt, tok, span in ((3, "3in2", 2 * d), (6, "6in4", 4 * d)):
            if k + cnt > n or t % span:
                continue
            gs = [groups[onsets[j]] for j in range(k, k + cnt)]
            if not all(_convertible(x) and x["root"] == g["root"] for x in gs):
                continue
            ids = {beams[j] for j in range(k, k + cnt) if beams[j] is not None}
            if cnt == 6:
                # one sextuplet only for 16ths/32nds beamed alone as six (rests
                # before the beam count in: a tuplet's rest is mostly its first)
                lead = 0
                while lead < cnt - 2 and gs[lead]["kind"] == "rest" \
                        and not any(s.startswith("beam:") for s in gs[lead]["suffixes"]):
                    lead += 1
                body = gs[lead:]
                first, last = body[0]["suffixes"], body[-1]["suffixes"]
                inner = any(s.startswith("beam:") for x in body[1:-1] for s in x["suffixes"])
                if g["root"] not in SEXTUPLET_TYPES or "beam:begin" not in first \
                        or "beam:end" not in last or inner:
                    continue
            elif not all(_tiles(beams, b, k, cnt) for b in ids):
                continue
            yield (int(len(ids) > 1), (k, cnt, tok), k + cnt, t + span)

    def best(k, t):
        if t > length:
            return None
        if k == n:
            return (0, 0, ()) if t == length else None
        key = (k, t)
        if key in memo:
            return memo[key]
        res = None
        for cost, grp, k2, t2 in options(k, t):
            sub = best(k2, t2)
            if sub is None:
                continue
            cand = (sub[0] + cost, sub[1] + (grp is not None), ((grp,) if grp else ()) + sub[2])
            if res is None or cand[:2] < res[:2]:
                res = cand
        memo[key] = res
        return res

    r = best(0, t0)
    return None if r is None else list(r[2])


def _apply(groups, lane, plan):
    for k, cnt, tok in plan:
        members = lane["onsets"][k:k + cnt]
        for j, i in enumerate(members):
            stop = lane["onsets"][k + j + 1] if k + j + 1 < len(lane["onsets"]) else lane["end"]
            for x in range(i, stop):       # the note and its chord members
                g = groups[x]
                if g["kind"] in ("backup", "forward", "attr") or "grace" in g["prefixes"]:
                    continue
                g["suffixes"].insert(0, tok)
            g = groups[i]
            mark = "tuplet:start" if j == 0 else "tuplet:stop" if j == cnt - 1 else None
            if mark:
                at = max((p + 1 for p, s in enumerate(g["suffixes"]) if _before_tuplet(s)), default=0)
                g["suffixes"].insert(at, mark)


def _rebackup(old, new, bar_len=None):
    """Recompute every run of backups after changed lanes: a backup that went
    to time x of the lane before it goes to where x moved (a run as long as
    bar_len went to the bar line). -> new group list, or None if a length
    cannot be written."""
    out, t_old, t_new, lane, i = [], F(0), F(0), {F(0): F(0)}, 0
    while i < len(new):
        g = new[i]
        if g["kind"] == "backup":
            j, back = i, F(0)
            while j < len(new) and new[j]["kind"] == "backup":
                back += group_duration(old[j]) or F(0)
                j += 1
            target_old = F(0) if bar_len is not None and back == bar_len else max(F(0), t_old - back)
            target_new = F(0) if target_old == 0 else lane.get(target_old)
            if target_new is None or target_new > t_new:
                return None
            if t_new > target_new:
                toks = _duration_tokens("backup", t_new - target_new)
                if toks is None:
                    return None
                out += [{"kind": "backup", "prefixes": [], "voice": None, "root": toks[k + 1], "suffixes": []}
                        for k in range(0, len(toks), 2)]
            t_old, t_new, lane, i = target_old, target_new, {target_old: target_new}, j
            continue
        out.append(g)
        if g["kind"] != "attr" and "grace" not in g["prefixes"] and "chord" not in g["prefixes"]:
            t_old += group_duration(old[i]) or F(0)
            t_new += group_duration(g) or F(0)
            lane[t_old] = t_new
        i += 1
    return out


def _copy(groups):
    return [dict(g, prefixes=list(g.get("prefixes", [])), suffixes=list(g.get("suffixes", [])),
                 tokens=list(g.get("tokens", []))) for g in groups]


def _bar_info(bar, meter):
    """-> (note groups, meter in force, lanes with notes or None, has a
    group that could be a triplet, has tuplets already)."""
    groups = note_groups(bar)
    for g in groups:
        if g["kind"] == "attr" and "time" in g["tokens"]:
            try:
                b = int(next(x for x in g["tokens"] if x.startswith("beats:")).split(":")[1])
                bt = int(next(x for x in g["tokens"] if x.startswith("beat-type:")).split(":")[1])
                meter = (b, bt)
            except (StopIteration, ValueError):
                pass
    notes = [g for g in groups if g["kind"] != "attr"]
    if any(g["root"] == "rest:measure" for g in notes):
        return groups, meter, None, False, False
    lanes = [ln for ln in _lanes(groups) if ln["onsets"]]
    return (groups, meter, lanes, any(_convertible(g) for g in notes),
            any(s in TMOD for g in notes for s in g["suffixes"]))


def _backup_length(groups):
    """The bar length the reader's backups show: the length of the backup
    runs that land inside the bar (after a voice that ran past it), when
    they all agree and it is a length that takes triplets; else None."""
    lens, t, runs = set(), F(0), {i: (j, back) for i, j, back in _backup_runs(groups)}
    i = 0
    while i < len(groups):
        g = groups[i]
        if i in runs:
            j, back = runs[i]
            if t > back:
                lens.add(back)
            t, i = max(F(0), t - back), j
            continue
        if g["kind"] != "attr" and "grace" not in g["prefixes"] and "chord" not in g["prefixes"]:
            t += group_duration(g) or F(0)
        i += 1
    return next(iter(lens)) if len(lens) == 1 and lens <= SIMPLE_LENGTHS else None


def _bar_lanes(groups, length):
    return [ln for ln in _lanes(groups, length) if ln["onsets"]]


def _convert_bar(groups, lanes, length):
    """Make every lane longer than `length` end there. -> (new groups, number
    of tuplet groups) or None if any long lane has no exact fit."""
    new = _copy(groups)
    made = 0
    for ln in lanes:
        if ln["t1"] <= length:
            continue
        plan = _fit(new, ln["onsets"], ln["t0"], length)
        if not plan:
            return None
        _apply(new, ln, plan)
        made += len(plan)
    if not made:
        return None
    new = _rebackup(groups, new, length)
    return (new, made) if new is not None else None


def infer_tuplets(tokens, report=False, rules=(1, 2, 3)):
    """One system's LMX tokens -> the same with unmarked tuplets written
    (see the module doc). Tokens before the first `measure` are kept."""
    tokens = list(tokens)
    if "measure" not in tokens:
        return (tokens, 0) if report else tokens
    head = tokens[:tokens.index("measure")]
    bars = split_measures(tokens)
    meter, info, shown = None, [], []
    for b in bars:
        groups, meter, lanes, has3, hastup = _bar_info(b, meter)
        full = F(meter[0] * 4, meter[1]) if meter else None
        length = full if full is not None else (_backup_length(groups) if lanes else None)
        if lanes and length is not None:
            lanes = _bar_lanes(groups, length)     # backups as long as the bar go to the bar line
        info.append((groups, full, lanes, has3, hastup))
        shown.append(length if full is None else None)
    out, made, evidence = [None] * len(bars), 0, set()

    def convert(k, length):
        nonlocal made
        r = _convert_bar(info[k][0], _bar_lanes(info[k][0], length), length)
        if r:
            out[k], n = r
            made += n
        return bool(r)

    # 1. a written time signature; 2. the bar's own shorter voices
    for k, (groups, full, lanes, has3, hastup) in enumerate(info):
        if not lanes:
            continue
        ends = sorted({ln["t1"] for ln in lanes})
        if full is not None:
            evidence.add(full)
            if ends[-1] > full and 1 in rules and sum(ln["t1"] > full for ln in lanes) == 1:
                convert(k, full)
        elif len(ends) > 1 and 2 in rules:
            for length in ([shown[k]] if shown[k] in ends[:-1] else [] if shown[k] else ends[:-1]):
                if length not in SIMPLE_LENGTHS or sum(ln["t1"] > length for ln in lanes) != 1:
                    continue
                if convert(k, length):
                    evidence.add(length)
                    break
        elif hastup or (not has3 and 0 < k < len(bars) - 1):
            evidence.add(ends[0])      # a bar that adds up with tuplets, or with nothing to make one
    # 3. the system's length for bars whose voices all end at one longer length
    if len(evidence) == 1 and 3 in rules:
        length = next(iter(evidence))
        for k, (groups, full, lanes, has3, hastup) in enumerate(info):
            if out[k] is None and full is None and lanes and has3:
                ends = {ln["t1"] for ln in lanes}
                if len(ends) == 1 and next(iter(ends)) > length:
                    convert(k, length)
    res = list(head)
    for k, b in enumerate(bars):
        if out[k] is None:
            res += b
        else:
            res.append("measure")
            for g in out[k]:
                res += group_tokens(g)
    return (res, made) if report else res
