"""Single-expiry iVX-style variance, standardized third moment and 25-delta skew."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Quality:
    min_variance_ratio: float = 0.01
    max_delta_gap: float = 0.20
    max_virtual_strikes: int = 2
    min_strike_coverage: float = 0.70

    def __post_init__(self):
        if not (
            0 <= self.min_variance_ratio < 1
            and 0 < self.max_delta_gap <= 1
            and 0 < self.min_strike_coverage <= 1
        ):
            raise ValueError("质量阈值超出范围")
        if not isinstance(self.max_virtual_strikes, int) or not 0 <= self.max_virtual_strikes <= 8:
            raise ValueError("虚拟档数必须是 0 至 8 的整数")


def black_price(f, k, discount, width, put):
    """Discounted Black price. width is sigma * sqrt(T)."""
    sign = np.where(put, -1.0, 1.0)
    d1 = np.log(f / k) / width + width / 2
    return discount * sign * (f * ndtr(sign * d1) - k * ndtr(sign * (d1 - width)))


def implied(f, strikes, years, rate, prices, put):
    """Solve IV and forward delta only inside strict Black bounds."""
    f, k, t, r, price, put = np.broadcast_arrays(f, strikes, years, rate, prices, put)
    discount = np.exp(-r * t)
    intrinsic = discount * np.maximum(np.where(put, k - f, f - k), 0.0)
    cap = discount * np.where(put, k, f)
    ok = (f > 0) & (t > 0) & np.isfinite(price) & (price > intrinsic) & (price < cap)
    iv, delta = np.full(f.shape, np.nan), np.full(f.shape, np.nan)
    if not np.any(ok):
        return iv, delta
    ff, kk, tt, dd, pp, target = f[ok], k[ok], t[ok], discount[ok], put[ok], price[ok]
    lo, hi = np.zeros(len(ff)), np.ones(len(ff))
    for _ in range(5):
        below = black_price(ff, kk, dd, hi, pp) < target
        if not below.any():
            break
        hi[below] *= 2
    for _ in range(45):
        mid = (lo + hi) / 2
        below = black_price(ff, kk, dd, mid, pp) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    width = (lo + hi) / 2
    d1 = np.log(ff / kk) / width + width / 2
    iv[ok] = width / np.sqrt(tt)
    delta[ok] = np.where(pp, -ndtr(-d1), ndtr(d1))
    return iv, delta


def integration(strikes, calls, puts, f, years, rate, quality):
    n, s = calls.shape
    row = np.arange(n)
    # The attachment requires the closest strike strictly below F, even at F == K.
    center = np.searchsorted(strikes, f, side="left") - 1
    ci = np.clip(center, 0, s - 1)
    k0 = strikes[ci]
    left = strikes[None, :] < k0[:, None]
    right = strikes[None, :] > k0[:, None]
    price = np.where(left, puts, calls)
    price[row, ci] = (puts[row, ci] + calls[row, ci]) / 2
    keep = np.isfinite(price) & (price > 0)
    pos = np.arange(s)
    prev = np.maximum.accumulate(np.where(keep, pos, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(keep, pos, s)[:, ::-1], axis=1)[:, ::-1]
    prev = np.pad(prev[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    nxt = np.pad(nxt[:, 1:], ((0, 0), (0, 1)), constant_values=s)
    low, high = strikes[np.maximum(prev, 0)], strikes[np.minimum(nxt, s - 1)]
    widths = np.where(prev < 0, high - strikes, np.where(nxt == s, strikes - low, (high - low) / 2))
    coverage = keep.mean(axis=1)
    eligible = (
        np.isfinite(f)
        & (f > 0)
        & (center >= 0)
        & keep[row, ci]
        & (keep & left).any(1)
        & (keep & right).any(1)
        & (coverage >= quality.min_strike_coverage)
    )
    area = np.exp(rate * years)[:, None] * np.where(keep, price, 0.0) * widths / strikes**2
    displacement = f / k0 - 1
    total_var = 2 * area.sum(1) - displacement**2
    total_var = np.where(eligible & (total_var >= 0), total_var, np.nan)
    log_kf = np.log(strikes[None, :] / f[:, None])
    ell = np.log(k0 / f)
    p1 = -area.sum(1) + ell + displacement
    area2 = (2 * (1 - log_kf) * area).sum(1)
    correction = 2 * ell * displacement + ell**2 / 2
    p2 = area2 + correction
    p3 = (3 * (2 * log_kf - log_kf**2) * area).sum(1) + ell**2 * (ell + 3 * displacement)
    variance = p2 - p1**2
    scale = np.maximum(np.abs(area2), np.abs(correction) + p1**2)
    ratio = np.divide(variance, scale, out=np.full(n, np.nan), where=scale > 0)
    stable = eligible & (variance > 0) & (ratio >= quality.min_variance_ratio)
    skew = np.full(n, np.nan)
    skew[stable] = (p3 - 3 * p1 * p2 + 2 * p1**3)[stable] / variance[stable] ** 1.5
    return (
        total_var,
        skew,
        eligible,
        ratio,
        coverage,
        np.where((center >= 0) & np.isfinite(f), k0, np.nan),
        variance,
        area2,
        correction,
    )


def delta_wing(ivs, deltas, target, allowed, max_gap):
    # Find genuinely observed deltas on both sides of the target.
    valid = allowed & np.isfinite(ivs) & np.isfinite(deltas)
    low = np.where(valid & (deltas <= target + 1e-12), deltas, -np.inf)
    high = np.where(valid & (deltas >= target - 1e-12), deltas, np.inf)
    row = np.arange(len(ivs))
    il, ih = low.argmax(1), high.argmin(1)
    dl, dh = low[row, il], high[row, ih]
    ok = np.isfinite(dl) & np.isfinite(dh) & (dh - dl <= max_gap)
    weight = np.divide(target - dl, dh - dl, out=np.zeros(len(row)), where=ok & (dh - dl > 1e-12))
    weight = np.clip(weight, 0.0, 1.0)
    value = np.sqrt((1 - weight) * ivs[row, il] ** 2 + weight * ivs[row, ih] ** 2)
    return (
        np.where(ok, value, np.nan),
        np.where(np.isfinite(dl), dl, np.nan),
        np.where(np.isfinite(dh), dh, np.nan),
    )


def atm_iv(strikes, f, iv):
    row = np.arange(len(f))
    available = np.isfinite(iv)
    pos = np.arange(len(strikes))
    lower = np.where(available & (strikes <= f[:, None]), pos, -1).max(1)
    upper = np.where(available & (strikes >= f[:, None]), pos, len(pos)).min(1)
    ok = (lower >= 0) & (upper < len(pos))
    l, h = np.maximum(lower, 0), np.minimum(upper, len(pos) - 1)
    weight = np.divide(
        np.log(f / strikes[l]), np.log(strikes[h] / strikes[l]), out=np.zeros(len(f)), where=ok & (l != h)
    )
    return np.where(ok, np.sqrt((1 - weight) * iv[row, l] ** 2 + weight * iv[row, h] ** 2), np.nan)


def virtual_variance(k, call, put, f, t, rate, iv, quality):
    """Limited BS strike completion, anchored only in that cutoff's observed OTM IVs."""
    budget = quality.max_virtual_strikes
    unavailable = (np.nan, 0, np.nan, "")
    valid = np.isfinite(iv) & (iv > 0)
    if budget == 0 or valid.sum() < 2 or len(k) < 2 or not np.isfinite(f) or f <= 0:
        return unavailable
    lattice = list(k)
    while np.count_nonzero(np.asarray(lattice) < f) < 2:
        candidate = lattice[0] - (k[1] - k[0])
        if len(lattice) - len(k) >= budget or candidate <= 0:
            return unavailable
        lattice.insert(0, candidate)
    while lattice[-1] <= f:
        if len(lattice) - len(k) >= budget:
            return unavailable
        lattice.append(lattice[-1] + (k[-1] - k[-2]))
    grid = np.asarray(lattice)
    c, p = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    loc = np.searchsorted(grid, k)
    c[loc], p[loc] = call, put
    center = grid[np.searchsorted(grid, f, side="left") - 1]
    need_c = (grid >= center) & ~np.isfinite(c)
    need_p = (grid <= center) & ~np.isfinite(p)
    need = need_c | need_p
    count = int(need.sum())
    if count == 0 or count > budget:
        return unavailable
    vols = np.sqrt(np.interp(np.log(grid), np.log(k[valid]), iv[valid] ** 2))
    discount = np.exp(-rate * t)
    for price, missing, is_put in ((c, need_c, False), (p, need_p, True)):
        price[missing] = black_price(f, grid[missing], discount, vols[missing] * np.sqrt(t), is_put)
    result = integration(
        grid, c[None, :], p[None, :], np.array([f]), np.array([t]), np.array([rate]), quality
    )[0][0]
    if not np.isfinite(result):
        return unavailable
    levels = ",".join(format(x, ".12g") for x in grid[need])
    return result, count, center, levels


def evaluate_term(k, call, put, years, rate, quality):
    n = len(years)
    row = np.arange(n)
    difference = call - put
    distance = np.where(np.isfinite(difference), np.round(np.abs(difference), 12), np.inf)
    chosen = np.argmin(distance, axis=1)
    f = k[chosen] + np.exp(rate * years) * difference[row, chosen]
    f = np.where((f > 0) & np.isfinite(f), f, np.nan)
    total, skew, coverage_ok, ratio, coverage, k0, variance, area2, correction = integration(
        k, call, put, f, years, rate, quality
    )
    below = k <= f[:, None]
    mid = np.where(below, put, call)
    # An exactly ATM, parity-equivalent call is usable if the put is absent.
    exact_call = (k == f[:, None]) & ~np.isfinite(mid) & np.isfinite(call)
    mid = np.where(exact_call, call, mid)
    iv, delta = implied(f[:, None], k, years[:, None], rate[:, None], mid, below & ~exact_call)
    vput, pl, ph = delta_wing(iv, delta, -0.25, k < f[:, None], quality.max_delta_gap)
    vcall, cl, ch = delta_wing(iv, delta, 0.25, k > f[:, None], quality.max_delta_gap)
    atm = atm_iv(k, f, iv)
    spread = (vput - vcall) / atm
    virtual = np.zeros(n, dtype=int)
    vix_k0 = k0.copy()
    virtual_levels = np.full(n, "", dtype=object)
    if quality.max_virtual_strikes:
        for i in np.flatnonzero(~coverage_ok & np.isfinite(f) & np.isfinite(rate)):
            total[i], virtual[i], vix_k0[i], virtual_levels[i] = virtual_variance(
                k, call[i], put[i], f[i], years[i], rate[i], iv[i], quality
            )
    v_status = np.where(
        np.isfinite(total), "ok", np.where(coverage_ok, "negative_variance", "strike_coverage")
    )
    m_status = np.where(np.isfinite(skew), "ok", np.where(coverage_ok, "unstable_moment", "strike_coverage"))
    d_status = np.where(
        np.isfinite(spread), "ok", np.where(np.isfinite(atm), "delta_unbracketed", "atm_unavailable")
    )
    common = np.where(~np.isfinite(rate), "missing_rate", np.where(~np.isfinite(f), "no_forward_pair", ""))
    return {
        "total_variance": total,
        "standardized_skew": skew,
        "iv_spread": spread,
        "forward": f,
        "forward_strike": np.where(np.isfinite(f), k[chosen], np.nan),
        "k0": k0,
        "vix_k0": vix_k0,
        "virtual_strike_levels": virtual_levels,
        "strike_coverage": coverage,
        "moment_variance_ratio": ratio,
        "virtual_strikes": virtual,
        "moment_variance": variance,
        "moment_area2": area2,
        "moment_correction2": correction,
        "put_delta_lo": pl,
        "put_delta_hi": ph,
        "call_delta_lo": cl,
        "call_delta_hi": ch,
        "atm_iv": atm,
        "vix_status": np.where(common != "", common, v_status),
        "moment_skew_status": np.where(common != "", common, m_status),
        "delta_skew_status": np.where(common != "", common, d_status),
    }
