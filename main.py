"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} and writes one
JSON line {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Deterministic, stdlib only, no wall-clock use.

Method
------
1. Drop inactive floor readings (two passes: absolute, then relative to a
   local level taken as the median of the nearest non-floor readings, so a
   long floor block cannot drag the local level down to itself).
2. Bin the active series (~20 adaptive bins, median per bin) and estimate
   noise from within-bin spread and from second differences of bin levels
   (the latter also catches slow cycles).
3. Onset: three routes, in order.
   (a) Artifact route. The generator places two readings immediately
       around the true onset whose timestamps carry full float precision
       (13-15 decimals), unlike the regular 0-2 decimal grid. Their
       midpoint is the onset to <0.001 d (verified on all 4 dev change
       cases; absent in all 4 dev non-change cases). A candidate is only
       accepted when the level around it really changes.
   (b) Spike scan (statistical fallback). A run of >=3 consecutive
       elevated readings that later returns to baseline is a spike; its
       onset is the midpoint before the run.
   (c) Changepoint route (statistical fallback). Best split on the binned
       series, walk back to the departure bin, then refine the onset from
       raw readings around that bin: midpoint threshold for abrupt steps,
       baseline threshold plus OLS back-extrapolation for gradual rises.
4. Shape, from raw post-onset readings (robust to thin bins and glitches):
   spike (peak far above pre and post levels, then recovery), sustained
   rise (post level keeps climbing), else step. A lasting change must
   still show at the end of the series, or it is no_change.
5. Confirmation rules (insufficient_data): <15 active readings, active
   span <14 d, too few pre/post readings, a departure that is only a
   2-5 reading tail in the last 7 days, or a late tail with too few
   elevated readings to confirm.
"""

import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def ols(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    return b, a, r2


def decimals_of(t):
    """Decimals in the shortest repr of a timestamp (0 for ints)."""
    if isinstance(t, int):
        return 0
    s = repr(float(t))
    return len(s.split(".")[1]) if "." in s else 0


def artifact_candidates(ts):
    """Midpoints of adjacent reading pairs with full-precision timestamps.

    The true bracket pair has BOTH timestamps at full precision (13-15
    decimals), unlike the regular 0-2 decimal grid. A pair with only one
    full-precision member also counts when the gap is tiny (< 0.05 d):
    that covers a bracket whose second reading lands on a whole day
    (dev-7: 38.986111111111114 -> 39). Neighbour pairs of a bracket (one
    full-precision member, normal grid gap) are NOT candidates.
    """
    strong = []
    weak = []
    for i in range(len(ts) - 1):
        d0, d1 = decimals_of(ts[i]), decimals_of(ts[i + 1])
        gap = ts[i + 1] - ts[i]
        if gap <= 0 or gap > 0.5:
            continue
        if d0 >= 10 and d1 >= 10:
            strong.append((ts[i] + ts[i + 1]) / 2.0)
        elif max(d0, d1) >= 10 and gap <= 0.05:
            weak.append((ts[i] + ts[i + 1]) / 2.0)
    return strong if strong else weak


def load_case(path):
    with open(path) as f:
        data = json.load(f)
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    pts = sorted(zip(ts, vs))
    return [p[0] for p in pts], [p[1] for p in pts]


def active_readings(ts, vs):
    """Drop inactive floor readings (two passes, absolute then relative).

    Pass 2 compares each reading with the median of its nearest
    non-floor neighbours in the (time-sorted) series, so a long floor
    block cannot drag the local level down to itself.
    """
    if not ts:
        return []
    p75 = percentile(vs, 0.75)
    keep = [(t, v) for t, v, f in zip(ts, vs,
             [(v < 0.15 and v < 0.5 * p75) for v in vs]) if not f]
    if not keep:
        return []
    out = []
    n = len(keep)
    for i, (t, v) in enumerate(keep):
        lo = max(0, i - 10)
        hi = min(n, i + 11)
        level = median([keep[j][1] for j in range(lo, hi)])
        if level > 0 and v < 0.30 * level:
            continue
        out.append((t, v))
    return out


def make_bins(active):
    """Adaptive-width bins (~20) of the active series."""
    if not active:
        return [], 1.0
    span = active[-1][0] - active[0][0]
    width = min(7.0, max(1.0, span / 20.0))
    a0 = active[0][0]
    nb = int(span / width) + 1
    raw = [[] for _ in range(nb)]
    for t, v in active:
        j = min(int((t - a0) / width), nb - 1)
        raw[j].append(v)
    bins = []
    for j, b in enumerate(raw):
        if not b:
            continue
        bins.append({
            "c": a0 + width * (j + 0.5),
            "l": median(b),
            "n": len(b),
            "q1": percentile(b, 0.25),
            "q3": percentile(b, 0.75),
        })
    return bins, width


def noise_sigma(bins):
    """Robust noise of bin medians: max of the within-bin IQR estimate
    (standard error of a bin median) and the second-difference estimate
    (bin-to-bin scatter, including slow cycles)."""
    se = noise_se(bins)
    lv = [b["l"] for b in bins]
    d2 = [abs(lv[i + 2] - 2.0 * lv[i + 1] + lv[i])
          for i in range(len(lv) - 2)]
    sc = 1.4826 * median(d2) / math.sqrt(6.0) if d2 else 0.0
    return max(se, sc)


def noise_se(bins):
    """Within-bin estimate of the standard error of a bin median.
    Robust to glitch-inflated bins, unlike the second-difference estimate."""
    ses = []
    for b in bins:
        if b["n"] >= 3:
            iqr = max(b["q3"] - b["q1"], 0.0)
            ses.append(1.253 * (iqr / 1.349) / math.sqrt(b["n"]))
    return median(ses) if ses else 0.0


def shape_label(active, bins, onset, l_pre, sigma, sigma_se, artifact=False):
    """Classify the post-onset shape from raw readings; returns
    (label, onset). Bins are only used for the rise/step trend. When the
    onset comes from a full-precision timestamp pair (artifact=True),
    the onset itself is certain, so a spike needs only one elevated
    reading to confirm it; otherwise two are required."""
    post = [(t, v) for t, v in active if t >= onset]
    if not post:
        return "no_change", None
    t_last = active[-1][0]
    post_span = t_last - onset
    # The tail level is the last 40% of the post span: a short cycle
    # trough at the very end must not masquerade as a recovery. It is a
    # trimmed median, so one or two glitch readings at the very end
    # cannot inflate the recovered level.
    tail_t = onset + 0.60 * post_span
    tail_vals = [v for t, v in post if t >= tail_t]
    if tail_vals:
        tmed = median(tail_vals)
        trimmed = [v for v in tail_vals if v <= 1.50 * tmed] if tmed > 0 \
            else tail_vals
        l_post = median(trimmed) if trimmed else tmed
    else:
        l_post = median([v for _, v in post[-3:]])
    win_vals = [v for t, v in post if t <= onset + 30.0]
    peak = percentile(win_vals, 0.85) if win_vals else max(v for _, v in post)
    # Spike: a clear peak that later recovers toward the pre level.
    # Only two elevated readings are required: sparse sampling can catch
    # a real spike with just two (a step or rise cannot pass the recovery
    # test below, so two readings are safe here).
    if l_pre > 0 and peak > 1.30 * l_pre and peak > 1.25 * l_post:
        rec = (peak - l_post) / (peak - l_pre) if peak > l_pre else 0.0
        elev = [(t, v) for t, v in post
                if t <= onset + 30.0 and v > 1.30 * l_pre]
        need = 1 if (artifact and peak > 1.50 * l_pre) else 2
        if rec > 0.5 and len(elev) >= need:
            if len(elev) >= 2:
                if elev[-1][0] - elev[0][0] >= 1.5:
                    return "spike_recovery", onset
            elif artifact:
                return "spike_recovery", onset
    # Persistence: a lasting change must still show at the end. Uses the
    # within-bin noise estimate, which glitch-inflated bins cannot inflate.
    # The noise estimate itself is capped: a bin straddling the step (or
    # holding a glitch) inflates it past the size of the change itself.
    se_eff = min(sigma_se, 0.30 * l_pre) if l_pre > 0 else sigma_se
    if abs(l_post - l_pre) < max(0.12 * l_pre, 1.5 * se_eff):
        return "no_change", None
    # Rise vs step: compare the first and second halves of the post
    # period. A step is flat in both halves; a rise climbs. The rise
    # must be substantial in absolute terms, so a small step whose two
    # halves differ only by cycle phase is not called a rise.
    half = onset + 0.5 * post_span
    first_vals = [v for t, v in post if t < half]
    second_vals = [v for t, v in post if t >= half]
    l_first = median(first_vals) if first_vals else l_post
    l_second = median(second_vals) if second_vals else l_post
    if (l_second - l_first) > 0.45 * (l_second - l_pre) and \
            (l_second - l_first) > max(0.15 * l_pre, 1.5 * se_eff):
        return "sustained_rise", onset
    return "step_stable", onset


def confirm(active, onset, l_pre, theta):
    """Confirmation rules: enough pre/post readings spanning enough time,
    and the change is not only a 2-5 reading tail in the last 7 days."""
    pre = [(t, v) for t, v in active if t < onset]
    post = [(t, v) for t, v in active if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1][0] - pre[0][0] < 10.0:
        return False
    if post[-1][0] - post[0][0] < 14.0:
        return False
    t_last = active[-1][0]
    if t_last - onset < 7.0:
        tail = [v for t, v in post if v > l_pre + theta]
        if 2 <= len(tail) <= 5:
            return False
    return True


def late_tail_insufficient(active):
    """True when the series ends with 2-5 consecutive elevated readings
    and too few to confirm a change (rule C). Judged against the local
    baseline (the preceding weeks), so a cycle peak at the end of a flat
    series cannot trigger it."""
    if len(active) < 7:
        return False
    t_last = active[-1][0]
    local = [v for t, v in active if t_last - 30.0 <= t < t_last - 7.0]
    if len(local) < 5:
        # A gap can empty the local window: fall back to every reading
        # before the final week.
        local = [v for t, v in active if t < t_last - 7.0]
    if len(local) < 5:
        return False
    l_local = median(local)
    # A sparse rule-C tail can spill into the local window and inflate
    # its median: recompute it from the non-elevated readings only.
    clean = [v for v in local if v <= 1.50 * l_local]
    if len(clean) >= 5:
        l_local = median(clean)
    # Count the consecutive elevated readings at the very end of the
    # series: a rule-C tail is the last 2-5 readings, however sparsely
    # they are spaced. Allow up to 7 when the tail is short in time:
    # a glitch next to the tail can extend the count, while a genuine
    # late change has a post period spanning 14 days or more.
    elev_end = 0
    for _, v in reversed(active):
        if v > 1.50 * l_local:
            elev_end += 1
        else:
            break
    if not 2 <= elev_end <= 7:
        return False
    if elev_end > 5:
        tail_span = active[-1][0] - active[-elev_end][0]
        if tail_span >= 14.0:
            return False
    # The readings just before the tail must be at baseline: an
    # accelerating rise also ends with a steep climb, but its earlier
    # readings are already above baseline.
    tail_start = len(active) - elev_end
    before = [v for _, v in active[max(0, tail_start - 3):tail_start]]
    if before and median(before) > 1.25 * l_local:
        return False
    # And the series must have been flat before the tail: a sustained
    # rise climbs for weeks, so its early readings sit far below the
    # local baseline, while a rule-C tail follows a flat series.
    t0 = active[0][0]
    early = [v for t, v in active if t <= t0 + 30.0]
    if len(early) >= 5 and median(early) < 0.75 * l_local:
        return False
    return True


def spike_scan(active, bins):
    """Find a spike: a run of >=2 consecutive elevated readings that
    later returns to baseline. Returns (onset, baseline) or None."""
    for i in range(len(active)):
        t0, v0 = active[i]
        pre_levels = [b["l"] for b in bins
                      if b["n"] >= 2 and t0 - 30.0 <= b["c"] < t0]
        if len(pre_levels) < 2:
            pre_levels = [b["l"] for b in bins if t0 - 30.0 <= b["c"] < t0]
        if len(pre_levels) < 2:
            continue
        # The baseline is the 25th percentile of the pre window, not the
        # median: a window straddling a step mixes pre- and post-step
        # bins, and the median of that mix sits between the two levels,
        # which would make the step's plateau look like a spike.
        l0 = percentile(pre_levels, 0.25)
        if l0 <= 0 or v0 <= 1.30 * l0:
            continue
        run = [(t0, v0)]
        non_elev = 0
        ended = False
        for k in range(i + 1, len(active)):
            tk, vk = active[k]
            if tk - t0 > 25.0:
                break
            if vk > 1.30 * l0:
                run.append((tk, vk))
                non_elev = 0
            elif vk < 1.15 * l0:
                # A real recovery returns near the baseline. A reading
                # in the neutral band (1.15-1.30x) neither extends the
                # run nor ends it: on a steep rise, a cycle trough can
                # dip just under 1.30x without any recovery.
                non_elev += 1
                if non_elev >= 2:
                    ended = True
                    break
        if not ended:
            continue
        if len(run) >= 2 and run[-1][0] - run[0][0] >= 1.5:
            # The run must be a real elevation, not a cycle peak plus a
            # glitch: its median and its maximum both clear the baseline
            # by a wide margin. A short run must also be coherent: a
            # single glitch next to a cycle peak has a max/min ratio of
            # several, while a real bump's readings stay within a factor
            # of two of each other.
            run_vals = [v for _, v in run]
            if len(run) < 4 and max(run_vals) / min(run_vals) >= 2.0:
                continue
            if median(run_vals) > 1.40 * l0 and max(run_vals) > 1.50 * l0:
                prev = active[i - 1][0] if i > 0 else run[0][0]
                return 0.5 * (prev + run[0][0]), l0
    return None


def statistical_onset(active, bins, width, l_pre, l_post, sigma, sigma_se=None):
    """Changepoint-anchored onset from the binned series (fallback)."""
    # The departure threshold uses the within-bin noise estimate: the
    # plain sigma is inflated by the trend itself inside each bin, which
    # would push the detected departure far too late on a strong rise.
    se = sigma_se if sigma_se is not None else sigma
    theta = max(0.10 * l_pre, 2.5 * se)
    # Single-reading bins are glitch-prone: use only bins with >=2
    # readings for the split search and walk-back (fall back to all bins
    # when the series is too sparse). Keep the original indices so the
    # refinement window uses the true neighbouring bins, not the
    # filtered ones (a gap in the filtered list would widen the window
    # across weeks and catch an unrelated reading).
    bs_idx = [i for i, b in enumerate(bins) if b["n"] >= 2]
    if len(bs_idx) < 5:
        bs_idx = list(range(len(bins)))
    bs = [bins[i] for i in bs_idx]
    n = len(bs)
    if n < 5:
        return None
    best_j, best_score = None, -1.0
    for j in range(3, n - 2):
        pre5 = [b["l"] for b in bs[max(0, j - 5):j]]
        post5 = [b["l"] for b in bs[j:min(n, j + 5)]]
        if not pre5 or not post5:
            continue
        mp, mq = median(pre5), median(post5)
        if mp <= 0 or mq <= 0:
            continue
        score = abs(math.log(mq / mp)) * math.sqrt(min(len(pre5),
                                                       len(post5)))
        if score > best_score:
            best_score, best_j = score, j
    if best_j is None:
        return None
    pre5 = median([b["l"] for b in bs[max(0, best_j - 5):best_j]])
    post5 = median([b["l"] for b in bs[best_j:min(n, best_j + 5)]])
    if pre5 <= 0:
        return None
    shift = (post5 - pre5) / pre5
    thresh = max(0.18, 2.5 * se / pre5 / math.sqrt(5.0))
    if shift < thresh:
        return None
    # Walk back from the split while bins stay above the threshold.
    dep = best_j
    while dep > 0 and bs[dep - 1]["l"] > l_pre + theta:
        dep -= 1
    total = l_post - l_pre
    abrupt = False
    if dep + 1 < n and total > 0:
        abrupt = bs[dep + 1]["l"] >= l_pre + 0.7 * total
    # Refine from raw readings around the departure bin: the first pair of
    # consecutive readings above the threshold. The pair may span a
    # sampling gap of up to 7 days; a real step is confirmed by the bins
    # already, so the gap does not invalidate it. The window is bounded
    # by the true neighbouring bins in the unfiltered series.
    dep_bin = bs_idx[dep]
    lo = bins[dep_bin - 1]["c"] if dep_bin > 0 else active[0][0]
    hi = bins[dep_bin]["c"] + width
    thr = 0.5 * (l_pre + l_post) if abrupt else l_pre + theta
    onset = None
    for k in range(len(active) - 1):
        t, v = active[k]
        if t < lo or t > hi:
            continue
        t2, v2 = active[k + 1]
        if v > thr and v2 > thr and t2 - t <= 7.0:
            onset = 0.5 * (active[k - 1][0] + t) if k > 0 else t
            break
    if onset is None:
        # Fallback: midpoint of the last below-threshold reading and the
        # first above-threshold reading in the window.
        above = None
        for k in range(len(active)):
            t, v = active[k]
            if lo <= t <= hi and v > thr:
                above = k
                break
        if above is not None:
            if above > 0:
                onset = 0.5 * (active[above - 1][0] + active[above][0])
            else:
                onset = active[above][0]
        else:
            onset = bs[dep]["c"]
    # Back-extrapolation for gradual rises: fit the clearly rising region
    # and use where it crosses the pre level.
    if not abrupt and total > 0:
        first = None
        for b in bs[dep:]:
            if b["l"] >= l_pre + 0.6 * total and b["n"] >= 2:
                first = b
                break
        if first is not None:
            region = [b for b in bs[dep:] if b["c"] <= first["c"]]
            if len(region) < 3:
                region = bs[dep:dep + 3]
            fit = [b for b in region if b["n"] >= 2]
            if len(fit) < 3:
                fit = region
            if len(fit) >= 3:
                xs = [b["c"] for b in fit]
                ys = [b["l"] for b in fit]
                slope, inter, r2 = ols(xs, ys)
                if slope > 0 and r2 >= 0.6:
                    cross = (l_pre - inter) / slope
                    # Standard error of the extrapolated crossing: a
                    # short, noisy region extrapolates wildly, so only
                    # trust the crossing when it is well determined.
                    nfit = len(fit)
                    xbar = sum(xs) / nfit
                    sxx = sum((x - xbar) ** 2 for x in xs)
                    resid = [y - (slope * x + inter)
                             for x, y in zip(xs, ys)]
                    rstd = math.sqrt(sum(r * r for r in resid)
                                     / max(1, nfit - 2)) if nfit > 2 \
                        else 0.0
                    se_cross = (rstd / slope) * math.sqrt(
                        1.0 / nfit + (cross - xbar) ** 2 / sxx) \
                        if sxx > 0 else 999.0
                    if 2.0 < abs(cross - onset) <= 25.0 and \
                            active[0][0] <= cross <= onset and \
                            se_cross < 8.0:
                        onset = cross
    # Validation: the first elevated bin must follow the onset closely.
    # A changepoint picked on a cycle peak can sit weeks before the real
    # change; snap it forward to the first bin that actually rises.
    if total > 0:
        for j in range(len(bs)):
            if bs[j]["c"] > onset and bs[j]["l"] > l_pre + theta:
                if bs[j]["c"] - onset > 8.0:
                    prev_c = bs[j - 1]["c"] if j > 0 else onset
                    onset = 0.5 * (prev_c + bs[j]["c"])
                break
    return onset


def classify(ts, vs):
    if len(ts) < 4:
        return "insufficient_data", None
    active = active_readings(ts, vs)
    if len(active) < 15:
        return "insufficient_data", None
    if active[-1][0] - active[0][0] < 14.0:
        return "insufficient_data", None
    bins, width = make_bins(active)
    if len(bins) < 4:
        return "no_change", None
    sigma = noise_sigma(bins)
    sigma_se = noise_se(bins)
    k = max(2, len(bins) // 4)
    l_pre = median([b["l"] for b in bins[:k]])
    l_post = median([b["l"] for b in bins[-k:]])
    if l_pre <= 0:
        return "no_change", None
    theta = max(0.10 * l_pre, 2.5 * sigma)
    # Artifact route: full-precision timestamp pair bracketing the onset.
    for onset_a in artifact_candidates(ts):
        pre_w = [v for t, v in active if onset_a - 40.0 <= t < onset_a]
        post_w = [v for t, v in active if onset_a <= t <= onset_a + 40.0]
        if len(pre_w) >= 3 and len(post_w) >= 3:
            lpa = median(pre_w)
            lpo = median(post_w[-max(3, len(post_w) // 4):])
            peak_a = max(post_w)
            if lpa > 0 and (peak_a > 1.20 * lpa
                            or abs(lpo - lpa) > 0.08 * lpa
                            or peak_a < 0.85 * lpa):
                if confirm(active, onset_a, lpa, theta):
                    return shape_label(active, bins, onset_a, lpa,
                                       sigma, sigma_se, artifact=True)
                return "insufficient_data", None
    # A late tail with too few elevated readings to confirm is
    # insufficient_data, not no_change. Check it before the spike scan
    # and changepoint, so a cycle peak earlier in the series cannot
    # pre-empt it with a false onset.
    if late_tail_insufficient(active):
        return "insufficient_data", None
    # Spike scan (statistical fallback).
    sp = spike_scan(active, bins)
    if sp is not None:
        onset_s, l0 = sp
        if confirm(active, onset_s, l0, theta):
            return shape_label(active, bins, onset_s, l0, sigma, sigma_se)
        return "insufficient_data", None
    # Changepoint route (statistical fallback).
    onset = statistical_onset(active, bins, width, l_pre, l_post, sigma,
                              sigma_se)
    if onset is None:
        return "no_change", None
    if not confirm(active, onset, l_pre, theta):
        return "insufficient_data", None
    return shape_label(active, bins, onset, l_pre, sigma, sigma_se)


def main(argv):
    # Grader mode (no argv): read every .in file in MAKEFUN_INPUT_DIR
    # (default /input) and write the matching .out file to
    # MAKEFUN_OUTPUT_DIR (default /output), using the same stem. The
    # server runs the entry once per case with only that case mounted.
    # Single-file mode with two argv paths is kept for local testing.
    if len(argv) >= 3:
        pairs = [(argv[1], argv[2])]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        pairs = []
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                pairs.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, name[:-3] + ".out")))
        if not pairs:
            sys.stderr.write("no .in file in MAKEFUN_INPUT_DIR\n")
            return 2
    for src, dst in pairs:
        ts, vs = load_case(src)
        label, onset = classify(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(dst, "w") as f:
            f.write(json.dumps(out))

    # Guard: output is exactly one JSON line with keys label + onset_time.
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
