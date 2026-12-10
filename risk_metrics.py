"""Point-in-time option snapshots and minute risk metrics, based on the SSE iVX document."""

import argparse
import itertools
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from term_metrics import Quality, evaluate_term

METRICS = ("vix", "moment_skew", "delta_skew")
KEY = ["expiry", "cp", "strike"]
SLOTS = np.array([10, 20, 30, 40, 50, 59])
STARTS = np.r_[570:690, 780:897]
YEAR = 365 * 86400.0
TARGET = 30 * 86400.0
SOURCES = (
    "missing",
    "last_in_spread",
    "mid_outside",
    "bid_last",
    "ask_last",
    "last_only",
    "mid_no_trade",
    "bid_settle",
    "ask_settle",
    "settle_only",
    "auction",
    "pre_halt",
    "quote_only",
)


def beijing(values):
    parsed = (
        values
        if pd.api.types.is_datetime64_any_dtype(values.dtype)
        else pd.to_datetime(values, format="mixed", errors="raise")
    )
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        raise ValueError("同列时区必须一致；无时区时间按北京时间")
    return parsed.astype("datetime64[ns]")


def normalized_codes(values, *, first_character=False):
    """Normalize each distinct label once, preserving nullable strings and row order."""
    codes, unique = pd.factorize(values, sort=False)
    labels = pd.Index(unique, dtype="string").str.strip().str.upper()
    if first_character:
        labels = labels.str[:1]
    return pd.Series(labels.array.take(codes, allow_fill=True), index=values.index)


def contract_keys(frame):
    x = frame.copy()
    if "symbol" in x and any(name not in x for name in ("product", "cp", "strike")):
        sym = x.symbol.astype("string").str.extract(r"^(IO|HO|MO)\d{4}-([CP])-(\d+(?:\.\d+)?)$")
        for name, j in (("product", 0), ("cp", 1), ("strike", 2)):
            if name not in x:
                x[name] = sym[j]
    for col in ["product", *KEY]:
        if col not in x:
            raise ValueError(f"缺少 {col}")
    x["expiry"] = beijing(x.expiry)
    x["expiry"] = x.expiry.mask(x.expiry.eq(x.expiry.dt.normalize()), x.expiry + pd.Timedelta(hours=15))
    x["cp"] = normalized_codes(x.cp)
    x["product"] = normalized_codes(x["product"])
    x["strike"] = pd.to_numeric(x.strike, errors="raise").astype(float)
    if (
        x[["expiry", "product", "cp", "strike"]].isna().any().any()
        or x["product"].eq("").any()
        or not x.cp.isin(["C", "P"]).all()
        or not (np.isfinite(x.strike) & x.strike.gt(0)).all()
    ):
        raise ValueError("品种、实际到期、C/P 和正行权价必须完整")
    return x


def marks(snapshots, quote_only=False):
    aliases = {
        "snapshot_time": "asof",
        "instrumentID": "symbol",
        "maturity_date": "expiry",
        "bidPrice1": "bid",
        "askPrice1": "ask",
        "B1": "bid",
        "S1": "ask",
        "bidVolume1": "bid_size",
        "askVolume1": "ask_size",
        "BV1": "bid_size",
        "SV1": "ask_size",
        "VOLUME": "volume",
        "LASTPX": "last",
        "lastPrice": "last",
        "PRESETTLE": "pre_settle",
        "preSettlePrice": "pre_settle",
        "AUCTIONPX": "auction_price",
        "TRADINGPHASE": "phase",
    }
    x = contract_keys(snapshots.rename(columns={a: b for a, b in aliases.items() if b not in snapshots}))
    if not x.columns.is_unique or not {"asof", "bid", "ask"} <= set(x):
        raise ValueError("输入需要唯一的 asof、bid 和 ask 等字段")
    if "volume" not in x and not quote_only:
        raise ValueError("正式选价需要当日累计成交量 volume；仅有盘口时可显式启用 quote_only")
    x["asof"] = beijing(x["asof"])
    x["quote_time"] = beijing(x.quote_time) if "quote_time" in x else x["asof"]
    if x["asof"].isna().any() or x.quote_time.gt(x["asof"]).any():
        raise ValueError("截面时间缺失或盘口更新时间晚于截面")
    groups = ["product", "day", *KEY]
    x["day"] = x["asof"].dt.normalize()
    x = x.sort_values(["asof", "quote_time"], kind="stable").reset_index(drop=True)
    if x.duplicated(["asof", "product", *KEY]).any():
        raise ValueError("同一截面同一合约有重复；请先按行情序号消歧")
    grouped = x.groupby(groups, sort=False)
    if "contract_id" in x and grouped.contract_id.nunique().gt(1).any():
        raise ValueError("同一期限、方向、行权价映射到多个合约；请先选可比的标准合约")

    def number(col):
        if col not in x:
            return np.full(len(x), np.nan)
        return pd.to_numeric(x[col], errors="raise").to_numpy(dtype=float, na_value=np.nan)

    b, a, v, last, prev, auction = [
        number(c) for c in ("bid", "ask", "volume", "last", "pre_settle", "auction_price")
    ]
    live_b, live_a = np.isfinite(b) & (b > 0), np.isfinite(a) & (a > 0)
    bad = (b < 0) | (a < 0) | (live_b & live_a & (a < b)) | np.isinf(b) | np.isinf(a) | (v < 0)
    for col, live in (("bid_size", live_b), ("ask_size", live_a)):
        qty = number(col)
        bad |= np.isfinite(qty) & ((qty < 0) | (live != (qty > 0)))
    traded, no_trade = np.isfinite(v) & (v > 0), v == 0
    last = np.where((last > 0) & np.isfinite(last), last, np.nan)
    prev = np.where((prev > 0) & np.isfinite(prev), prev, np.nan)
    both, only_b, only_a, neither = live_b & live_a, live_b & ~live_a, live_a & ~live_b, ~live_b & ~live_a
    inside = (b <= last) & (last <= a)
    mid = (b + a) / 2
    rules = [
        (traded & both & inside, last),
        (traded & both & ~inside & np.isfinite(last), mid),
        (traded & only_b, np.maximum(b, last)),
        (traded & only_a, np.minimum(a, last)),
        (traded & neither, last),
        (no_trade & both, mid),
        (no_trade & only_b, np.maximum(b, prev)),
        (no_trade & only_a, np.minimum(a, prev)),
        (no_trade & neither, prev),
    ]
    value, source = np.full(len(x), np.nan), np.zeros(len(x), dtype=np.int8)
    for i, (condition, price) in enumerate(rules, start=1):
        good = condition & np.isfinite(price) & ~bad
        value[good], source[good] = price[good], i
    if quote_only:
        good = ~np.isfinite(v) & both & ~bad
        value[good], source[good] = mid[good], SOURCES.index("quote_only")
    phase = normalized_codes(x.phase, first_character=True) if "phase" in x else pd.Series("", index=x.index)
    halted = phase.isin(["V", "M", "N"]).to_numpy()
    if "halted" in x:
        if not x.halted.isin([True, False, 0, 1]).all():
            raise ValueError("halted 需要布尔值")
        halted |= x.halted.to_numpy(bool)
    invalid = (x.quote_time.isna() | x.quote_time.dt.normalize().ne(x.day)).to_numpy()
    # Ignore a replayed older book if a newer timestamp was already observed.
    order = grouped.quote_time.cummax()
    late = x.quote_time.notna() & x.quote_time.lt(order)
    invalid |= late.to_numpy()
    if "ambiguous" in x:
        invalid |= pd.to_numeric(x.ambiguous, errors="raise").fillna(0).ne(0).to_numpy()
    # P/H are suspensions, U/C/O may be auctions; their bid/ask are not continuous books.
    invalid |= phase.isin(["P", "H", "S", "B", "E", "U", "C", "O"]).to_numpy()
    value[halted | invalid] = np.nan
    have_auction = halted & np.isfinite(auction) & (auction > 0)
    if halted.any():
        prior = pd.Series(value).groupby(grouped.ngroup().to_numpy(), sort=False).ffill().to_numpy()
        value[halted], source[halted] = prior[halted], SOURCES.index("pre_halt")
    value[have_auction], source[have_auction] = auction[have_auction], SOURCES.index("auction")
    value[invalid] = np.nan
    source[~np.isfinite(value)] = 0
    return x.assign(mark=value, source=source).loc[~late].copy()


def choose_terms(expiries, day):
    """Roll once per Beijing trading date using the document's natural-day rule."""
    eligible = sorted({pd.Timestamp(e) for e in expiries if (pd.Timestamp(e).normalize() - day).days > 7})
    if not eligible:
        return None, None, "no_eligible_month"
    near = eligible[0]
    if (near.normalize() - day).days >= 30:
        return near, None, "single_near"
    if len(eligible) < 2 or (eligible[1].normalize() - day).days < 30:
        return near, None, "missing_30d_bracket"
    return near, eligible[1], "interpolated"


def roster_day(roster, product, day, quotes):
    if roster is None:
        return quotes.groupby(KEY, sort=False)["asof"].min().rename("available_at").reset_index()
    d = roster[roster["product"].eq(product)].copy()
    if "trade_date" in d:
        d = d[d.trade_date.eq(day)]
    if "list_date" in d:
        d = d[d.list_date.le(day)]
    if "delist_date" in d:
        d = d[d.delist_date.ge(day)]
    d = d[d.expiry.ge(day)]
    if d.duplicated(KEY).any():
        raise ValueError("挂牌清单在当日有重复合约键")
    if "available_at" not in d:
        d["available_at"] = day
    return d[KEY + ["available_at"]]


def rates_for(rates, rate, product, expiry, cuts):
    if rates is None:
        return np.full(len(cuts), rate)
    match = rates[rates.expiry.eq(expiry)]
    if "product" in match:
        match = match[match["product"].eq(product)]
    if match.empty:
        return np.full(len(cuts), np.nan)
    series = match.set_index("available_at").rate.sort_index()
    return series.reindex(cuts, method="ffill").to_numpy(dtype=float)


def book_matrices(rows, contracts, cuts, book_mode, max_book_age_seconds):
    columns = pd.MultiIndex.from_frame(contracts[KEY])
    values = np.full((len(cuts), len(columns)), np.nan)
    source = np.zeros(values.shape, dtype=np.int8)
    age = np.full(values.shape, np.nan)
    times = cuts.to_numpy(dtype="datetime64[ns]")
    tick_minute = times.astype("datetime64[m]")
    positions = {key: j for j, key in enumerate(columns)}
    event = rows["asof"].to_numpy(dtype="datetime64[ns]")
    quote = rows.quote_time.to_numpy(dtype="datetime64[ns]")
    marks_array, tags = rows.mark.to_numpy(), rows.source.to_numpy()
    for key, indices in rows.groupby(KEY, sort=False).indices.items():
        j = positions.get(key, -1)
        if j < 0:
            continue
        i = np.searchsorted(event[indices], times, side="right") - 1
        read = indices[np.maximum(i, 0)]
        updated = quote[read]
        ok = (i >= 0) & ~np.isnat(updated)
        seconds = (times - updated) / np.timedelta64(1, "s")
        if book_mode == "minute":
            ok &= updated.astype("datetime64[m]") == tick_minute
        elif book_mode == "bounded":
            ok &= seconds <= max_book_age_seconds
        values[ok, j] = marks_array[read[ok]]
        source[ok, j] = tags[read[ok]]
        age[ok, j] = seconds[ok]
    return columns, values, source, age


def term_book(expiry, active, columns, values, sources, ages, sl):
    strikes = np.unique(active.loc[active.expiry.eq(expiry), "strike"].to_numpy())
    prices, tags, seconds = [], [], []
    for cp in ("C", "P"):
        idx = columns.get_indexer(pd.MultiIndex.from_product([[expiry], [cp], strikes]))
        known = active.loc[active.expiry.eq(expiry) & active.cp.eq(cp), "strike"]
        ok = (idx >= 0) & np.isin(strikes, known)
        prices.append(np.where(ok, values[sl][:, np.maximum(idx, 0)], np.nan))
        tags.append(np.where(ok, sources[sl][:, np.maximum(idx, 0)], 0))
        seconds.append(np.where(ok, ages[sl][:, np.maximum(idx, 0)], np.nan))
    return strikes, *prices, np.hstack(tags), np.hstack(seconds)


def price_day(
    rows, product, day, cuts, roster, rate, rates, quality, want_details, book_mode, max_book_age_seconds
):
    listing = roster_day(roster, product, day, rows).reset_index(drop=True)
    out = pd.DataFrame({"asof": cuts, "product": product, "term_method": "no_eligible_month"})
    out["near_expiry"], out["far_expiry"] = pd.NaT, pd.NaT
    out["near_weight"] = np.nan
    for col in (
        "near_days",
        "far_days",
        "delta_skew_near",
        "vix_virtual_strikes",
        "moment_variance_ratio_min",
        "delta_bracket_span_max",
        "settle_based_mark_share",
        "quote_only_mark_share",
        "oldest_mark_seconds",
    ):
        out[col] = np.nan
    for m in METRICS:
        out[m], out[m + "_status"] = np.nan, "no_eligible_month"
    details = []
    if listing.empty or len(cuts) == 0:
        status = "not_listed" if roster is not None else "no_input"
        out["term_method"] = status
        for m in METRICS:
            out[m + "_status"] = status
        return out, details
    columns, values, sources, ages = book_matrices(rows, listing, cuts, book_mode, max_book_age_seconds)
    starts = cuts.searchsorted(listing.available_at)
    bounds = np.unique(np.r_[0, starts, len(cuts)])
    for start, end in itertools.pairwise(bounds):
        sl = slice(start, end)
        rt = cuts[sl]
        active = listing.iloc[np.flatnonzero(starts <= start)]
        near, far, method = choose_terms(active.expiry, day)
        ix = out.index[sl]
        out.loc[ix, "term_method"] = method
        if near is not None:
            out.loc[ix, "near_expiry"] = near
        if method not in ("single_near", "interpolated"):
            for m in METRICS:
                out.loc[ix, m + "_status"] = method
            continue
        sec = (near - rt).total_seconds().to_numpy()
        out.loc[ix, "near_days"] = sec / 86400
        if far is None:
            w = np.ones(len(rt))
        else:
            out.loc[ix, "far_expiry"] = far
            out.loc[ix, "far_days"] = (far - rt).total_seconds().to_numpy() / 86400
            w = ((far - rt).total_seconds().to_numpy() - TARGET) / (far - near).total_seconds()
        out.loc[ix, "near_weight"] = w
        terms, mark_counts, settle_counts, quote_counts, oldest = [], [], [], [], []
        for role, expiry, weight in [("near", near, w), ("far", far, 1 - w)]:
            if expiry is None:
                continue
            k, c, p, tags, age = term_book(expiry, active, columns, values, sources, ages, sl)
            t = (expiry - rt).total_seconds().to_numpy() / YEAR
            r = rates_for(rates, rate, product, expiry, rt)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                result = evaluate_term(k, c, p, t, r, quality)
            # Same-day state may support quiet contracts. Each used expiry still
            # needs a valid update in the sampled minute to count as a new reading.
            slot_age = ((rt - rt.floor("min")).total_seconds().to_numpy())[:, None]
            fresh = (tags > 0) & (age <= slot_age)
            empty = ~fresh.any(1)
            j = np.searchsorted(k, result["forward_strike"]).clip(0, len(k) - 1)
            row = np.arange(len(j))
            pair_newest = np.minimum(age[row, j], age[row, j + len(k)])
            pair_oldest = np.maximum(age[row, j], age[row, j + len(k)])
            valid_forward = np.isfinite(result["forward"])
            stale_pair = valid_forward & (pair_newest > 60.0)
            count = (tags > 0).sum(1)
            max_age = np.where(count > 0, np.max(np.where(tags > 0, age, -1.0), axis=1), np.nan)
            mark_counts.append(count)
            settle_counts.append(((tags >= 7) & (tags <= 9)).sum(1))
            quote_counts.append((tags == SOURCES.index("quote_only")).sum(1))
            oldest.append(max_age)
            for metric, key in zip(METRICS, ("total_variance", "standardized_skew", "iv_spread")):
                result[key][empty | stale_pair] = np.nan
                result[metric + "_status"] = np.where(
                    empty,
                    "no_current_mark",
                    np.where(stale_pair, "stale_forward_pair", result[metric + "_status"]),
                )
            terms.append(result)
            if want_details:
                detail = pd.DataFrame(result)
                detail = detail.assign(
                    asof=rt,
                    product=product,
                    term=role,
                    expiry=expiry,
                    days=t * 365,
                    weight=weight,
                    risk_free_rate=r,
                    marked_contracts=count,
                    current_minute_marks=fresh.sum(1),
                    oldest_mark_seconds=max_age,
                    forward_pair_oldest_seconds=np.where(valid_forward, pair_oldest, np.nan),
                )
                for j, src in enumerate(SOURCES[1:], start=1):
                    detail[src + "_count"] = (tags == j).sum(1)
                details.append(detail)
        first, last = terms[0], terms[-1]
        out.loc[ix, "delta_skew_near"] = 100 * (1 + first["iv_spread"])
        # total_variance is T*sigma^2. Annualize only after interpolating total variance.
        denom = sec / YEAR if far is None else TARGET / YEAR
        for m, key in zip(METRICS, ("total_variance", "standardized_skew", "iv_spread")):
            v = first[key] if far is None else w * first[key] + (1 - w) * last[key]
            if m == "vix":
                v = 100 * np.sqrt(v / denom)
            elif m == "moment_skew":
                v = 100 - 10 * v
            else:
                v = 100 * (1 + v)
            status = np.where(
                first[m + "_status"] != "ok",
                np.char.add("near/", first[m + "_status"]),
                np.where(last[m + "_status"] != "ok", np.char.add("far/", last[m + "_status"]), "ok"),
            )
            out.loc[ix, m], out.loc[ix, m + "_status"] = v, status
        count = np.sum(mark_counts, axis=0)
        out.loc[ix, "vix_virtual_strikes"] = np.sum([t["virtual_strikes"] for t in terms], axis=0)
        out.loc[ix, "moment_variance_ratio_min"] = np.minimum.reduce(
            [t["moment_variance_ratio"] for t in terms]
        )
        spans = [t[side + "_delta_hi"] - t[side + "_delta_lo"] for t in terms for side in ("put", "call")]
        out.loc[ix, "delta_bracket_span_max"] = np.maximum.reduce(spans)
        out.loc[ix, "oldest_mark_seconds"] = np.fmax.reduce(oldest)
        for field, counts in (
            ("settle_based_mark_share", settle_counts),
            ("quote_only_mark_share", quote_counts),
        ):
            out.loc[ix, field] = np.divide(
                np.sum(counts, axis=0), count, out=np.full(len(ix), np.nan), where=count > 0
            )
    return out, details


def minute_table(snaps, carry_minutes):
    d = snaps.copy()
    d["end"] = d["asof"].dt.floor("min") + pd.Timedelta(minutes=1)
    g = d.groupby(["product", "end"], sort=True)
    fields = ["term_method", "near_expiry", "far_expiry", "near_weight", "near_days", "far_days"]
    out = d.drop_duplicates(["product", "end"], keep="last").set_index(["product", "end"])[fields].copy()
    mixed = g[fields[:3]].nunique(dropna=False).gt(1).any(axis=1)
    out.loc[mixed, "term_method"] = "mixed_within_minute"
    out.loc[mixed, ["near_expiry", "far_expiry"]] = pd.NaT
    out.loc[mixed, ["near_weight", "near_days", "far_days"]] = np.nan
    near_count = g.delta_skew_near.count()
    out["delta_skew_near_valid_samples"] = near_count
    out["delta_skew_near"] = g.delta_skew_near.mean().where((near_count >= 4) & ~mixed)
    out["vix_virtual_strikes"] = (
        d["vix_virtual_strikes"].where(d.vix.notna()).groupby([d["product"], d.end]).max()
    )
    out["moment_variance_ratio_min"] = g.moment_variance_ratio_min.min()
    out["delta_bracket_span_max"] = g.delta_bracket_span_max.max()
    out["settle_based_mark_share"] = g.settle_based_mark_share.mean()
    out["quote_only_mark_share"] = g.quote_only_mark_share.mean()
    out["oldest_mark_seconds"] = g.oldest_mark_seconds.max()
    for m in METRICS:
        n = g[m].count()
        real = g[m].mean().where(n >= 4)
        status = (
            d.loc[d[m + "_status"].ne("ok")]
            .groupby(["product", "end"])[m + "_status"]
            .agg(lambda s: s.value_counts().index[0])
            .reindex(n.index)
        )
        out[m], out[m + "_real"], out[m + "_valid_samples"] = real, real, n
        out[m + "_status"] = np.where(n >= 4, "ok", status.fillna("insufficient_cutoffs"))
    out = out.reset_index().rename(columns={"end": "asof"})
    groups = [out["product"], out["asof"].dt.normalize()]
    for m in METRICS:
        updated = out["asof"].where(out[m + "_real"].notna())
        if carry_minutes:
            src = updated.groupby(groups).ffill()
            eligible = (out["asof"] - src).le(pd.Timedelta(minutes=carry_minutes)) & out[m].isna()
            out.loc[eligible, m] = out[m + "_real"].groupby(groups).ffill()[eligible]
            updated = updated.where(~eligible, src)
        out[m + "_source_minute"] = updated
    return out


def calculate_risk_metrics(
    snapshots,
    *,
    frequency="snapshot",
    contracts=None,
    rate=0.02,
    rates=None,
    quality=None,
    quote_only=False,
    minute_ends=None,
    carry_minutes=0,
    return_details=False,
    book_mode="bounded",
    max_book_age_seconds=300,
    products=None,
):
    """Accept raw events or complete snapshots. All grouping and calendar rules use Beijing time."""
    if (
        frequency not in {"minute", "snapshot"}
        or not np.isfinite(rate)
        or carry_minutes < 0
        or book_mode not in {"minute", "bounded", "day"}
        or not np.isfinite(max_book_age_seconds)
        or max_book_age_seconds < 0
    ):
        raise ValueError("请检查频率、利率和沿用时长")
    x = marks(snapshots, quote_only)
    roster = None
    if contracts is not None:
        roster = contract_keys(contracts)
        for col in ("trade_date", "list_date", "delist_date", "available_at"):
            if col in roster:
                roster[col] = beijing(roster[col])
                if roster[col].isna().any():
                    raise ValueError(f"挂牌清单 {col} 不可缺失")
    if rates is not None:
        rates = rates.copy()
        for col in ("expiry", "available_at"):
            rates[col] = beijing(rates[col])
        rates["expiry"] = rates.expiry.mask(
            rates.expiry.eq(rates.expiry.dt.normalize()), rates.expiry + pd.Timedelta(hours=15)
        )
        rates["rate"] = pd.to_numeric(rates.rate, errors="raise")
        keys = [c for c in ("product", "expiry", "available_at") if c in rates]
        if (
            rates[keys].isna().any().any()
            or rates.duplicated(keys).any()
            or not np.isfinite(rates.rate).all()
        ):
            raise ValueError("利率曲线时点和期限键必须完整唯一")
    quality = Quality() if quality is None else quality
    explicit = None
    if minute_ends is not None:
        explicit = pd.DatetimeIndex(beijing(pd.Series(minute_ends))).unique().sort_values()
        if frequency != "minute" or not explicit.equals(explicit.floor("min")) or explicit.hasnans:
            raise ValueError("minute_ends 必须为完整的分钟结束时刻")
    jobs = set(x.groupby(["product", "day"]).groups)
    if explicit is not None and roster is not None:
        for day in explicit.normalize().unique():
            daily = roster[roster.trade_date.eq(day)] if "trade_date" in roster else roster
            jobs.update((s, day) for s in daily["product"].unique())
    if explicit is not None and products is not None:
        jobs.update((s, day) for s in products for day in explicit.normalize().unique())
    frames, detail_frames = [], []
    grouped = {key: v for key, v in x.groupby(["product", "day"], sort=False)}
    for product, day in sorted(jobs):
        rows = grouped.get((product, day), x.iloc[:0])
        if frequency == "minute":
            if explicit is None:
                s = day + pd.to_timedelta(STARTS, unit="min")
                starts = s[
                    (s >= rows["asof"].min().floor("min"))
                    & (s + pd.Timedelta(seconds=59) <= rows["asof"].max())
                ]
            else:
                starts = explicit[explicit.normalize() == day] - pd.Timedelta(minutes=1)
            cuts = pd.DatetimeIndex((starts.to_numpy()[:, None] + SLOTS.astype("timedelta64[s]")).ravel())
        else:
            cuts = pd.DatetimeIndex(rows["asof"].unique()).sort_values()
        if len(cuts):
            f, diags = price_day(
                rows,
                product,
                day,
                cuts,
                roster,
                rate,
                rates,
                quality,
                return_details,
                book_mode,
                max_book_age_seconds,
            )
            frames.append(f)
            detail_frames.extend(diags)
    if frames:
        result = pd.concat(frames, ignore_index=True)
        if frequency == "minute":
            result = minute_table(result, carry_minutes)
        result = result.sort_values(["asof", "product"], ignore_index=True)
    else:
        result = pd.DataFrame(
            columns=[
                "asof",
                "product",
                "term_method",
                "near_expiry",
                "far_expiry",
                "near_weight",
                "near_days",
                "far_days",
                "delta_skew_near",
                "vix_virtual_strikes",
                "moment_variance_ratio_min",
                "delta_bracket_span_max",
                "settle_based_mark_share",
                "quote_only_mark_share",
                "oldest_mark_seconds",
                *METRICS,
                *[m + "_status" for m in METRICS],
            ]
        )
        if frequency == "minute":
            result["delta_skew_near_valid_samples"] = 0
            for m in METRICS:
                result[m + "_real"], result[m + "_valid_samples"], result[m + "_source_minute"] = (
                    np.nan,
                    0,
                    pd.NaT,
                )
    result["rate_source"] = "asof_curve" if rates is not None else "fixed_parameter"
    result["fixed_rate"] = np.nan if rates is not None else rate
    first_cols = ["asof", "product", *METRICS]
    result = result[first_cols + [c for c in result if c not in first_cols]]
    if return_details:
        return result, pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    return result


def save(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix="".join(path.suffixes), delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots")
    parser.add_argument("--minute", action="store_true")
    parser.add_argument("--minute-end", action="append", help="已收齐行情的分钟结束时刻；可重复")
    parser.add_argument("--book-mode", choices=("minute", "bounded", "day"), default="bounded")
    parser.add_argument("--max-book-age-seconds", type=float, default=300)
    parser.add_argument("--contracts")
    parser.add_argument("--rate", type=float, default=0.02)
    parser.add_argument("--rates")
    parser.add_argument("--quote-only", action="store_true")
    parser.add_argument("--carry-minutes", type=int, default=0)
    parser.add_argument("--diagnostics")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    def read(path):
        return (
            pd.read_csv(path, dtype={"product": str, "contract_id": str}, low_memory=False) if path else None
        )

    result = calculate_risk_metrics(
        read(args.snapshots),
        frequency="minute" if args.minute else "snapshot",
        contracts=read(args.contracts),
        rate=args.rate,
        rates=read(args.rates),
        quote_only=args.quote_only,
        carry_minutes=args.carry_minutes,
        minute_ends=args.minute_end,
        book_mode=args.book_mode,
        max_book_age_seconds=args.max_book_age_seconds,
        return_details=bool(args.diagnostics),
    )
    if args.diagnostics:
        result, details = result
        save(details, args.diagnostics)
    save(result, args.output)


if __name__ == "__main__":
    main()
