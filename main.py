"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from the .in
file in MAKEFUN_INPUT_DIR and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR.  Python 3.13 standard library only.

Method (log space throughout, because case scales differ by ~60x):
  * split inactive floor stretches (long, very low, time-contiguous runs)
    from active readings; the floor level sits ~3 log units under baseline
  * keep only high-level readings for shape work, dropping isolated
    single-reading glitches; a sliding high quantile suppresses the low
    operating level that toggles rapidly underneath the baseline
  * baseline = the persistent high level before the change, found by
    clustering the pre-change readings and taking the highest cluster
    that spans a long time (a brief transient cannot win, a low
    operating level cannot win)
  * order: insufficient-data rules first, then spike (peak + recovery),
    then step vs rise (how fast the post-change level stops moving),
    else no_change; a brief mid-series transient is skipped, not a change
  * onset: step = mid-level crossing; spike = first elevated reading;
    rise = first low-threshold departure refined backwards with a
    hockey-stick fit, so slow-start rises are not found days late
"""

import json
import math
import os



def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _quantile(ordered, q):
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _mode_level(ts, vals, width=0.2, min_span_abs=0.0):
    """Most common level: median of the densest `width`-wide slice.

    A slice only counts as a real operating level when it holds enough
    readings (at least 2, at least 15% of the window) and its readings
    span a good part of the window (at least 15% of it, and at least
    `min_span_abs` days): a low operating level can be denser than
    the baseline by chance in a short window, and a brief transient
    is dense in count but spans almost no time.  Among the slices that
    qualify, the highest is taken: the baseline is the high operating
    level.  A narrow slice keeps two close sub-levels of the baseline
    apart, so the higher one wins.  Falls back to the densest slice
    when nothing qualifies.
    """
    pairs = sorted(zip(ts, vals), key=lambda p: p[1])
    if not pairs:
        return 0.0
    s = [v for _, v in pairs]
    n = len(s)
    if n == 1:
        return s[0]
    min_count = max(2, int(0.15 * n))
    span_all = max(t for t, _ in pairs) - min(t for t, _ in pairs)
    min_span = max(0.15 * span_all, min_span_abs)
    # Sliding window over the value-sorted readings; a monotonic
    # deque pair tracks the min and max time in the current slice in
    # amortised O(1), so the whole scan stays linear instead of
    # re-sorting the slice's times for every window.
    from collections import deque
    min_dq = deque()
    max_dq = deque()
    j = 0
    best = 0
    cands = []
    for i in range(n):
        ti = pairs[i][0]
        while min_dq and pairs[min_dq[-1]][0] >= ti:
            min_dq.pop()
        min_dq.append(i)
        while max_dq and pairs[max_dq[-1]][0] <= ti:
            max_dq.pop()
        max_dq.append(i)
        while s[i] - s[j] > width:
            if min_dq and min_dq[0] == j:
                min_dq.popleft()
            if max_dq and max_dq[0] == j:
                max_dq.popleft()
            j += 1
        c = i - j + 1
        if c > best:
            best = c
        if c < min_count:
            continue
        span = (pairs[max_dq[0]][0] - pairs[min_dq[0]][0]
                if c > 1 else 0.0)
        if span < min_span:
            continue
        cands.append(_median(s[j:i + 1]))
    if cands:
        return max(cands)
    # fallback: the densest slice, highest among the near-densest
    j = 0
    best = 0
    cands = []
    for i in range(n):
        while s[i] - s[j] > width:
            j += 1
        c = i - j + 1
        if c > best:
            best = c
    j = 0
    for i in range(n):
        while s[i] - s[j] > width:
            j += 1
        if i - j + 1 >= 0.5 * best:
            cands.append(_median(s[j:i + 1]))
    return max(cands) if cands else _median(s)


def _slope(xs, ys):
    """Least-squares slope of ys on xs (both non-empty, same length)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    if den <= 0.0:
        return 0.0
    return num / den


# ---------------------------------------------------------------------------
# Reading separation: floor stretches, glitches, smoothing
# ---------------------------------------------------------------------------

def _floor_mask(ts, ys):
    """Mark long, very low, time-contiguous stretches as inactive floor.

    A low reading is one far under the 90th percentile of the series.
    A maximal run of low readings is floor only when it holds several
    readings over several days AND its level sits far under the level of
    the remaining readings: that keeps a genuine pre-step baseline (which
    can also sit under a high plateau) and short low-operating-level runs
    out of the floor set.
    """
    n = len(ys)
    ordered = sorted(ys)
    p90 = _quantile(ordered, 0.90)
    low = [y < p90 - 2.0 for y in ys]
    rest = [y for y, is_low in zip(ys, low) if not is_low]
    ref = _median(rest) if rest else p90
    floor = [False] * n
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and low[j + 1]:
            j += 1
        if j - i + 1 >= 3 and ts[j] - ts[i] >= 2.5:
            if _median(ys[i:j + 1]) < ref - 2.2:
                for k in range(i, j + 1):
                    floor[k] = True
        i = j + 1
    return floor


def _glitch_free(ts, ys):
    """Drop isolated single readings that jump far from both neighbours.

    A genuine step or spike edge is safe: its two neighbours disagree
    with each other, so the test does not fire there.  A reading is
    also kept when another reading within a week sits at nearly the
    same level: a real level's readings recur (a spike's decay, a
    step's plateau, or a baseline reading standing alone between low
    operating-level readings), while a sensor glitch stands alone.
    """
    m = len(ys)
    keep = [True] * m
    for i in range(1, m - 1):
        a, b, c = ys[i - 1], ys[i], ys[i + 1]
        mid = 0.5 * (a + c)
        if abs(a - c) < 0.5 and abs(b - mid) > 0.8:
            alone = True
            for j in range(m):
                if j in (i - 1, i, i + 1):
                    continue
                if abs(ts[j] - ts[i]) > 7.0:
                    continue
                if abs(ys[j] - b) <= 0.5:
                    alone = False
                    break
            if alone:
                keep[i] = False
    return ([t for t, k in zip(ts, keep) if k],
            [y for y, k in zip(ys, keep) if k])


def _smooth(ys, win=11, q=0.70):
    """Centred sliding high quantile.

    The low operating level toggles rapidly under the baseline, so in any
    short window it is at most about half the readings; a 70th percentile
    tracks the high level instead, while a brief transient (a few
    readings) cannot lift it.  A centred window smears a sharp edge
    symmetrically, so mid-level crossings stay unbiased.
    """
    m = len(ys)
    half = win // 2
    out = []
    for j in range(m):
        a = j - half
        if a < 0:
            a = 0
        b = j + half + 1
        if b > m:
            b = m
        out.append(_quantile(sorted(ys[a:b]), q))
    return out


# ---------------------------------------------------------------------------
# Baseline, elevated runs, first elevated reading
# ---------------------------------------------------------------------------

def _window_level(ts, ys, t0, t1, q=0.70):
    """Level of the readings in [t0, t1].

    The low operating level toggles under the baseline, so a high
    quantile of the raw readings in a window follows the high level
    without the upward bias of a smoothed maximum.  But a quantile
    fails when the low level dominates the window (a dense tail of
    low readings at the end of the series), so the mode is used
    whenever the window holds enough readings: it finds the level
    the readings cluster on, however many low readings surround it.
    """
    pts = [(t, y) for t, y in zip(ts, ys) if t0 <= t <= t1]
    if len(pts) < 3:
        pts = [(t, y) for t, y in zip(ts, ys) if t0 - 5.0 <= t <= t1 + 5.0]
    if not pts:
        return 0.0
    if len(pts) >= 5:
        return _mode_level([t for t, _ in pts], [y for _, y in pts])
    return _quantile(sorted([y for _, y in pts]), q)


def _recent_baseline(ts, ys, dep_t):
    """Baseline from the raw readings just before the departure.

    The level immediately before the change is what matters: the series
    may have wandered between close sub-levels earlier on.  The mode
    over the 20 days before the departure (ending 7 days before it,
    because a smoothed departure can lag a sharp step by several days,
    so the last days before it may already be post-change) follows the
    high operating level while staying robust to the low operating
    level toggling underneath and to a brief transient.  Returns
    (level, sigma); falls back to the cluster estimate when the window
    holds too few readings.
    """
    pts = [(t, y) for t, y in zip(ts, ys) if dep_t - 20.0 <= t <= dep_t - 7.0]
    recent = [y for t, y in zip(ts, ys) if dep_t - 6.0 <= t <= dep_t]
    if len(pts) >= 5:
        level = _mode_level([t for t, _ in pts], [y for _, y in pts],
                            min_span_abs=3.0)
        vals = [y for _, y in pts]
        med = _median(vals)
        mad = _median([abs(v - med) for v in vals])
        sigma = _clamp(1.4826 * mad, 0.05, 0.12)
        return level, sigma
    if len(recent) >= 3:
        level = _quantile(sorted(recent), 0.65)
        med = _median(recent)
        mad = _median([abs(v - med) for v in recent])
        return level, _clamp(1.4826 * mad, 0.05, 0.12)
    return _baseline(ts, ys, dep_t - 2.0)


def _baseline(ts, ys, upto):
    """Baseline level and noise scale from readings before time `upto`.

    Values are split into clusters at gaps over 0.6 log units.  The
    baseline is the highest cluster whose readings span a long time: a
    brief restart transient forms a high cluster with a tiny span and
    loses, a low operating level forms a low cluster and loses.
    Returns (level, sigma) with sigma clipped to a sane range.
    """
    pts = [(t, y) for t, y in zip(ts, ys) if t < upto]
    if len(pts) < 3:
        pts = list(zip(ts, ys))
    if not pts:
        return 0.0, 0.10
    vals = sorted(y for _, y in pts)
    groups = []
    start = 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] - vals[i - 1] > 0.6:
            groups.append(vals[start:i])
            start = i
    info = []
    for g in groups:
        lo, hi = g[0], g[-1]
        tt = [t for t, y in pts if lo - 1e-9 <= y <= hi + 1e-9]
        span = (max(tt) - min(tt)) if len(tt) > 1 else 0.0
        info.append((_median(g), span, g))
    maxspan = max(s for _, s, _ in info)
    cands = [(lv, g) for lv, s, g in info if s >= 0.5 * maxspan]
    level, members = max(cands, key=lambda cg: cg[0])
    med = _median(members)
    mad = _median([abs(v - med) for v in members])
    sigma = _clamp(1.4826 * mad, 0.05, 0.12)
    return level, sigma


def _elevated_run(ts, ys, base, thr, start=0):
    """First tolerant run of readings above base+thr, from index start.

    A dip under the threshold ends the run only when the next elevated
    reading is more than a day and a half after the last one: a low
    operating level toggling underneath can put three low readings in
    a row, and a run must not be split by them, but a longer gap is a
    different event.  Returns (span_days, elevated_count, first_time,
    last_time) of that run, or (0.0, 0, None, None) when nothing is
    elevated.
    """
    m = len(ys)
    i = start
    while i < m and ys[i] <= base + thr:
        i += 1
    if i >= m:
        return (0.0, 0, None, None)
    first = i
    last = i
    count = 0
    j = i
    while j < m:
        if ys[j] > base + thr:
            last = j
            count += 1
        elif ts[j] - ts[last] > 1.5:
            break
        j += 1
    span = ts[last] - ts[first] if count else 0.0
    return (span, count, ts[first], ts[last])


def _first_elevated(ts, ys, base, thr, j0=0, confirm=8, confirm_thr=None):
    """Index of the first reading above base+thr whose following readings
    stay elevated (median of the next `confirm` readings above
    base+confirm_thr).  Returns None when there is none."""
    if confirm_thr is None:
        confirm_thr = thr
    m = len(ys)
    for i in range(j0, m):
        if ys[i] <= base + thr:
            continue
        nxt = ys[i:min(i + confirm, m)]
        if len(nxt) >= 2 and _median(nxt) > base + confirm_thr:
            return i
    return None


# ---------------------------------------------------------------------------
# Onset estimators
# ---------------------------------------------------------------------------

def _rise_onset(ts, ys, base, t_first, t_prev):
    """Refine a rise onset backwards with a hockey-stick fit.

    The first reading that clears a low threshold can sit days after a
    slow start.  Around it, fit y = base before tau and y = base +
    m*(t - tau) after tau over raw readings, and take the tau that
    minimises squared error.  The fit is anchored at the last reading
    clearly still on the baseline before the first elevated reading, so
    a slow pre-onset wander cannot drag the fit backwards.  Readings
    far under the baseline (low operating level) are left out of the
    fit.  The fit is only trusted when it lands earlier than the naive
    bracket midpoint and not absurdly early.
    """
    naive = 0.5 * (t_first + t_prev)
    anchor = t_prev
    for t, y in zip(ts, ys):
        if t_first - 15.0 <= t < t_first and abs(y - base) <= 0.08:
            anchor = t
    pts = [(t, y) for t, y in zip(ts, ys)
           if anchor <= t <= t_first + 12.0
           and base - 0.4 <= y <= base + 0.9]
    if len(pts) < 6:
        return naive

    def _sse_for(tau):
        num = 0.0
        den = 0.0
        sse_pre = 0.0
        npost = 0
        for t, y in pts:
            if t < tau:
                sse_pre += (y - base) ** 2
            else:
                num += (y - base) * (t - tau)
                den += (t - tau) ** 2
                npost += 1
        if den <= 0.0 or npost < 3:
            return None, None
        m = num / den
        if m < 0.0:
            m = 0.0
        sse = sse_pre
        for t, y in pts:
            if t >= tau:
                sse += (y - base - m * (t - tau)) ** 2
        return sse, m

    sse_naive, _ = _sse_for(naive)
    best = None
    tau = anchor - 6.0
    while tau <= t_first + 1e-9:
        sse, _ = _sse_for(tau)
        if sse is not None and (best is None or sse < best[0]):
            best = (sse, tau)
        tau += 0.25
    if best is None:
        return naive
    tau_fit = best[1]
    # trust the fit only when it clearly beats the naive bracket and
    # does not reach absurdly far back; and when the readings between
    # the fitted onset and the first elevated reading have actually
    # started rising — if they still sit on the baseline, the fit has
    # chased pre-onset wander and the bracket is the honest answer
    if (tau_fit < naive and t_first - tau_fit <= 15.0
            and (sse_naive is None or best[0] < 0.9 * sse_naive)):
        between = [y for t, y in pts if tau_fit <= t <= t_first]
        # the readings between the fitted onset and the first
        # elevated reading must actually climb: if their second
        # half sits no higher than their first, the fit has chased
        # pre-onset wander and the bracket is the honest answer
        if len(between) >= 2:
            half = max(1, len(between) // 2)
            rising = _median(between[-half:]) >= _median(between[:half]) + 0.10
        else:
            rising = True
        if rising:
            return tau_fit
    return naive


def _mid_cross_onset(ts, ys, base, plateau, j0=0):
    """Onset of a step as the mid-level crossing.

    The reference onset of a ramped step sits where the level crosses
    the midpoint between baseline and plateau (for an abrupt step that
    is the jump itself).  Returns the midpoint of the two raw readings
    bracketing that crossing, or None.
    """
    mid = 0.5 * (base + plateau)
    m = len(ys)
    for i in range(max(1, j0), m):
        if ys[i] <= mid:
            continue
        nxt = ys[i:min(i + 8, m)]
        if len(nxt) >= 2 and _median(nxt) > mid - 0.15:
            return 0.5 * (ts[i - 1] + ts[i])
    return None


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(ts, ys):
    """Return (label, onset_time or None) for log-values ys at times ts."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None

    # --- active readings: everything except inactive floor stretches ---
    floor = _floor_mask(ts, ys)
    at = [t for t, f in zip(ts, floor) if not f]
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- high-level readings for shape work ---
    ordered = sorted(ys)
    p90 = _quantile(ordered, 0.90)
    thr = p90 - 2.6
    ct = [t for t, y, f in zip(ts, ys, floor) if not f and y >= thr]
    cy = [y for t, y, f in zip(ts, ys, floor) if not f and y >= thr]
    if len(ct) < 10:
        ct = list(at)
        cy = [y for y, f in zip(ys, floor) if not f]
    st, sy = _glitch_free(ct, cy)
    sm = _smooth(sy)
    m = len(st)
    if m < 10:
        return "insufficient_data", None

    # --- rough baseline from the earliest raw readings ---
    # A window over the first fifth of the time span: a change can come
    # early, and a count-based window would then already hold many
    # post-change readings, letting the mode lock onto the new level.
    # The window is widened to at least 8 readings when the start is
    # sparse.  The mode is the highest among the near-densest slices
    # (a low operating level can be just as dense), and a brief
    # transient is dense nowhere.  Raw readings are used (not the
    # smoothed series) so a transient's smear cannot inflate it.
    # The window is widened while the winning level holds fewer than
    # three readings: a short early window can be dominated by the low
    # operating level by chance, and a level seen only once or twice
    # is not a baseline.
    frac = 0.2
    b0 = None
    while frac <= 0.5 + 1e-9:
        t_end = st[0] + frac * (st[-1] - st[0])
        early = [(t, y) for t, y in zip(st, sy) if t <= t_end]
        if len(early) < 8:
            early = list(zip(st[:8], sy[:8]))
        early = early[:40]
        b0 = _mode_level([t for t, _ in early], [y for _, y in early],
                         min_span_abs=3.0)
        if sum(1 for _, y in early if abs(y - b0) <= 0.1) >= 3:
            break
        frac += 0.1
    dep_thr = b0 + 0.10

    # --- rule C: a clear upward departure only at the very end ---
    # When the only elevation sits in the last few days, with just
    # 2-5 elevated readings, there is not enough post-onset evidence
    # to confirm a change.  A restart transient (decaying readings)
    # or a return to an earlier high regime does not count.  The
    # glitch-free core series is used so a lone sensor glitch cannot
    # pose as an elevation.
    pos = 0
    runs = []
    while pos < m:
        span, cnt, ft, lt = _elevated_run(st, sy, b0, 0.30, start=pos)
        if ft is None:
            break
        runs.append((span, cnt, ft, lt))
        pos = st.index(lt) + 1
    if runs:
        span, cnt, ft, lt = runs[-1]
        # The tail must be the first real elevation: earlier runs, if
        # any, are brief transients, not the start of a longer rise.
        earlier_real = any(s >= 3.0 for s, _, _, _ in runs[:-1])
        if (2 <= cnt <= 5 and st[-1] - lt < 7.0 and not earlier_real):
            i_first = st.index(ft)
            t_pre = st[i_first - 1] if i_first > 0 else st[0]
            mid = 0.5 * (t_pre + ft)
            if st[-1] - mid < 7.0:
                elev = [sy[k] for k in range(i_first, st.index(lt) + 1)
                        if sy[k] > b0 + 0.30]
                tail_level = _median(elev) if elev else b0
                pre = (_quantile(sorted(sy[:i_first]), 0.90)
                       if i_first >= 3 else None)
                decaying = (len(elev) >= 2 and elev[0] == max(elev)
                            and elev[-1] < max(elev) - 0.25)
                returns = pre is not None and tail_level <= pre + 0.15
                if not decaying and not returns:
                    return "insufficient_data", None

    # --- post-onset group, for the confirmation rules (active readings) ---
    def _confirm(onset):
        post = [t for t in at if t >= onset]
        pre = [t for t in at if t < onset]
        ok_post = len(post) >= 6 and (post[-1] - post[0] >= 12.0 if post else False)
        # Three pre-onset readings are enough when they span five
        # days: the onset can sit inside a floor stretch, where only
        # a few active readings precede it.
        ok_pre = len(pre) >= 3 and (pre[-1] - pre[0] >= 5.0 if pre else False)
        return ok_post and ok_pre, len(post), (post[-1] - post[0] if post else 0.0)

    # --- spike scan on the raw series, before the smoothed scan ---
    # A short spike never lifts the smoothed series: the 70th
    # percentile over an 11-reading window stays at baseline when the
    # spike is only a few readings, and a low operating level toggling
    # underneath dilutes it further.  So look for a spike directly: a
    # run of raw readings above b0+0.30 with at least two readings.
    # A restart transient is told apart by duration: the elevation
    # above b0+0.15 of a transient lasts about two days, a spike's
    # lasts four or more.  A step or a rise also makes such a run, but
    # its level stays up afterwards, so the spike test below rejects
    # it.  A run with no readings after it cannot show a recovery, so
    # it is not a spike.
    pos = 0
    while pos < m:
        span, cnt, first_t, last_t = _elevated_run(st, sy, b0, 0.30, start=pos)
        if first_t is None:
            break
        i_first = st.index(first_t)
        i_last = st.index(last_t)
        if span >= 1.0 and cnt >= 2:
            # How long the elevation above b0+0.15 lasts: from the
            # first elevated reading to the last one within the next
            # 15 days (gaps do not matter, a low operating level can
            # hide the elevation for days).  A transient is gone in
            # about two days; a spike's elevation lasts longer.
            elev15 = [t for t, y in zip(st, sy)
                      if first_t <= t <= first_t + 15.0 and y > b0 + 0.15]
            span15 = elev15[-1] - elev15[0] if elev15 else 0.0
            cnt15 = len(elev15)
            post_vals = [y for t, y in zip(st, sy)
                         if last_t + 1.0 <= t <= last_t + 15.0]
            if span15 >= 1.0 and cnt15 >= 2 and len(post_vals) >= 2:
                peak = max(sy[i_first:i_last + 1])
                # A spike holds its peak flat, so its first few
                # elevated readings sit close together; a transient
                # decays at once, so its first readings spread wide.
                elev = [y for y in sy[i_first:i_last + 1] if y > b0 + 0.30]
                first3 = elev[:3]
                if len(first3) >= 2 and max(first3) - min(first3) >= 0.35:
                    pos = i_last + 1
                    continue
                sbase, ssigma = _recent_baseline(st, sy, first_t)
                post_level = _quantile(sorted(post_vals), 0.70)
                # A spike starts from the baseline: the readings just
                # before the run must sit near the global baseline.  A
                # fragment of a step's plateau also passes the spike
                # test (its local baseline is the plateau itself and a
                # noise peak stands out), but the readings before it
                # are already at the plateau, far above the baseline.
                pre_pts = [(t, y) for t, y in zip(st, sy)
                           if first_t - 7.0 <= t < first_t]
                if len(pre_pts) >= 3:
                    pre_mode = _mode_level([t for t, _ in pre_pts],
                                           [y for _, y in pre_pts])
                    if abs(pre_mode - b0) > 0.5:
                        pos = i_last + 1
                        continue
                if (peak - sbase > max(0.35, 3.0 * ssigma)
                        and post_level - sbase < 0.5 * (peak - sbase)
                        and peak - post_level > 0.25):
                    onset = (0.5 * (st[i_first - 1] + st[i_first])
                             if i_first > 0 else first_t)
                    ok, _, _ = _confirm(onset)
                    if ok:
                        return "spike_recovery", onset
        pos = i_last + 1

    # --- first sustained departure, skipping brief mid-series transients ---
    def _is_transient(j):
        """True when the departure at index j is a brief excursion: the
        raw elevation above b0+0.15 lasts under 3 days and the smoothed
        series settles back near b0 within 15 days.  A spike's
        elevation lasts longer than that, a step or rise longer still."""
        span, cnt, _, _ = _elevated_run(st, sy, b0, 0.15, start=j)
        if cnt == 0:
            # No raw reading ever clears b0+0.15: this is a mild
            # departure (a small step or a slow rise), not an excursion
            # that could return to baseline.
            return False
        if span >= 3.0:
            return False
        dep_t = st[j]
        for k in range(j, m):
            if st[k] - dep_t > 15.0:
                break
            # The return is to the baseline itself (b0+0.05), not to
            # b0+0.15: a small step's level sits below b0+0.15, so
            # testing against b0+0.15 would fire vacuously on the
            # step's own plateau.
            if sm[k] <= b0 + 0.05:
                tail = sm[k:min(k + 10, m)]
                if len(tail) >= 3 and _median(tail) <= b0 + 0.05:
                    return True
        return False

    j_dep = None
    for j in range(m):
        if sm[j] > dep_thr:
            if _is_transient(j):
                continue
            j_dep = j
            break
    if j_dep is None:
        # A slow rise's first stage may never lift the smoothed
        # series past the threshold (a low operating level dilutes
        # it), so fall back to the first raw run above b0+0.30.
        span, cnt, ft, lt = _elevated_run(st, sy, b0, 0.30, start=0)
        if ft is not None and span >= 1.0 and cnt >= 2:
            j_dep = st.index(ft)
    if j_dep is None:
        # A very gentle first stage may not clear even +0.30: look
        # for a long, well-populated run just above the baseline.
        # The span and count keep a brief transient out.
        span, cnt, ft, lt = _elevated_run(st, sy, b0, 0.15, start=0)
        if ft is not None and span >= 5.0 and cnt >= 5:
            j_dep = st.index(ft)
    if j_dep is None:
        # A slow rise's readings can be too sparse for a run (gaps
        # wider than the dip tolerance split it), so look for a
        # 15-day window holding at least four readings above b0+0.15
        # whose median clears b0+0.20 and whose level does not decay:
        # a transient's readings fall from the first to the last,
        # a rise's do not.  A sliding window keeps this linear.
        j_end = 0
        for i in range(m):
            if j_end < i:
                j_end = i
            while j_end < m and st[j_end] <= st[i] + 15.0:
                j_end += 1
            win = [sy[k] for k in range(i, j_end) if sy[k] > b0 + 0.15]
            if len(win) >= 4 and _median(win) > b0 + 0.20:
                half = max(1, len(win) // 2)
                if _median(win[-half:]) >= _median(win[:half]):
                    j_dep = i
                    break
    if j_dep is None:
        return "no_change", None
    dep_t = st[j_dep]

    # --- refined baseline from readings just before the departure ---
    base, sigma = _recent_baseline(st, sy, dep_t)

    # --- shape metrics on the series after the departure ---
    # Levels come from high quantiles of the raw readings in a time
    # window, which follow the high operating level without the upward
    # bias a smoothed maximum would add.
    post_span = st[-1] - dep_t
    # The end level comes from the last fifth of the whole series,
    # not just of the post-departure span: a short post span would
    # shrink the window to a few days, where a dense tail of low
    # readings can outnumber the plateau.
    end_level = _window_level(st, sy, st[-1] - 0.2 * (st[-1] - st[0]),
                              st[-1])
    peak = max(sm[j_dep:])
    rise_total = end_level - base
    run_span, run_count, _, _ = _elevated_run(st, sy, base, 0.30, start=j_dep)
    return _finish(ts, ys, at, st, sy, sm, j_dep, base, sigma, end_level, peak,
                   rise_total, run_span, run_count, _confirm)


def _finish(ts, ys, at, st, sy, sm, j_dep, base, sigma, end_level, peak,
            rise_total, run_span, run_count, confirm_fn):
    """Shape decision and onset, given the departure and the metrics."""
    m = len(st)
    dep_t = st[j_dep]
    post_span = st[-1] - dep_t

    # --- spike: a clear peak that recovers most of the way back ---
    post_level = end_level
    is_spike = (
        peak - base > max(0.35, 3.0 * sigma)
        and post_level - base < 0.5 * (peak - base)
        and peak - post_level > 0.25
        and run_span >= 2.5
        and run_count >= 4
    )
    if is_spike:
        i = _first_elevated(st, sy, base, 0.30, j0=j_dep,
                            confirm=8, confirm_thr=0.15)
        if i is None or i == 0:
            onset = dep_t
        else:
            onset = 0.5 * (st[i - 1] + st[i])
        ok, _, _ = confirm_fn(onset)
        if ok:
            return "spike_recovery", onset
        return "insufficient_data", None

    # --- drift guard: a tiny, gradual lift is not a change ---
    if rise_total < 0.16:
        return "no_change", None
    if rise_total < 0.25:
        # A sharp step is detected late by the smoothed series (the
        # step already happened by the time it crosses), so look for
        # the sharp rise in the readings around the departure, not
        # only after it.
        sharp = False
        for j in range(max(0, j_dep - 10), m - 1):
            if sm[min(j + 10, m - 1)] - sm[j] > 0.10:
                sharp = True
                break
        if not sharp:
            return "no_change", None

    # --- step vs rise: how much of the lift is already done halfway ---
    # The reference time is the first low-threshold departure, not
    # the smoothed departure: a slow rise is detected late by the
    # smoothed series, so measuring from the late departure makes it
    # look like a step (most of the lift is already done by then).
    # Search from the start of the series, so an early slow start is
    # found even when the smoothed departure is days later.
    i_first = _first_elevated(st, sy, base, 0.15, j0=j_dep,
                              confirm=3, confirm_thr=0.10)
    t_ref = st[i_first] if i_first is not None else dep_t
    post_span_ref = st[-1] - t_ref
    if post_span_ref > 0:
        mid_t = t_ref + 0.6 * post_span_ref
        w = 0.1 * post_span_ref
        level60 = _window_level(st, sy, mid_t - w, mid_t + w)
        frac60 = (level60 - base) / rise_total if rise_total > 0 else 0.0
        # late creep: how much the level still climbs after 60% of
        # the way through.  A step is flat once it settles; a slowing
        # rise keeps creeping up, so its late level sits clearly
        # above its 60% level even though it reached 90% early.
        late_t = t_ref + 0.9 * post_span_ref
        level90 = _window_level(st, sy, late_t - w, late_t + w)
        late_creep = level90 - level60
        # time to reach 90% of the lift, on raw readings with confirmation
        t90 = None
        for i in range(j_dep, m):
            if sy[i] >= base + 0.9 * rise_total:
                nxt = sy[i:min(i + 3, m)]
                if len(nxt) >= 2 and _median(nxt) > base + 0.85 * rise_total:
                    t90 = st[i]
                    break
        t90_frac = (t90 - t_ref) / post_span_ref if t90 is not None else 1.0
    else:
        frac60, t90_frac, late_creep = 0.0, 1.0, 0.0

    if frac60 > 0.90 and t90_frac < 0.65 and late_creep < 0.08:
        # step: onset at the first departure from the baseline.  The
        # mid-level crossing is late for a ramped step with sparse
        # sampling (the first reading above the mid-level can sit
        # days after the ramp started), while the first reading above
        # base+0.15 brackets the ramp start for a ramp and the jump
        # for an abrupt step alike.  The bracket is taken on the full
        # series, not the glitch-free core: a floor stretch right
        # after the step still brackets it tightly (the first reading
        # after the last baseline reading, whatever its level), while
        # the core's next reading can sit days later.
        if i_first is None or i_first == 0:
            onset = dep_t
        else:
            # last full-series reading before the first elevated core
            # reading that still sits on the baseline, and the first
            # full-series reading after it
            t_lo = None
            for t, y in zip(ts, ys):
                if t < st[i_first] and abs(y - base) <= 0.30:
                    t_lo = t
            t_hi = None
            if t_lo is not None:
                for t in ts:
                    if t > t_lo:
                        t_hi = t
                        break
            # The full-series bracket is only trusted when the
            # plateau follows soon after it: a floor stretch that
            # predates the step (a long gap before the plateau) must
            # not masquerade as the step's bracket.
            if (t_lo is not None and t_hi is not None
                    and st[i_first] - t_hi <= 15.0):
                onset = 0.5 * (t_lo + t_hi)
            else:
                onset = 0.5 * (st[i_first - 1] + st[i_first])
        ok, _, _ = confirm_fn(onset)
        if ok:
            return "step_stable", onset
        return "insufficient_data", None

    # --- sustained rise: first low-threshold departure, refined back ---
    i = i_first
    if i is None or i == 0:
        onset = dep_t
    else:
        onset = _rise_onset(st, sy, base, st[i], st[i - 1])
    ok, _, _ = confirm_fn(onset)
    if not ok:
        return _unconfirmed(at, st, sy, base, onset)
    return "sustained_rise", onset


def _unconfirmed(at, st, sy, base, onset):
    """A departure that cannot be confirmed: a decaying tail transient
    is no change, anything else is insufficient data."""
    tail_t = [t for t, y in zip(st, sy) if t >= onset]
    tail_y = [y for t, y in zip(st, sy) if t >= onset]
    if len(tail_t) >= 3:
        sl = _slope(tail_t, tail_y)
        if sl < -0.04 and max(tail_y) - tail_y[-1] > 0.25:
            return "no_change", None
    return "insufficient_data", None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ts = [float(t) for t in data["timestamps"]]
            vs = [float(v) for v in data["values"]]
            pairs = sorted(zip(ts, vs))
            ts = [p[0] for p in pairs]
            ys = [math.log(p[1]) if p[1] > 0 else math.log(1e-12)
                  for p in pairs]
            label, onset = classify(ts, ys)
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = round(float(onset), 4)
            onset = _clamp(onset, ts[0], ts[-1]) if ts else onset
        result = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
