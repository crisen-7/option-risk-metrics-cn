import unittest

import numpy as np
import pandas as pd
import risk_metrics as rm
from scipy.special import ndtr
from term_metrics import Quality, evaluate_term

DAY = pd.Timestamp("2026-06-01")
CUT = DAY + pd.Timedelta(hours=9, minutes=30, seconds=10)


def chain(cut, days, vol=0.25, forward=100.0, strikes=None, rate=0.02):
    strikes = np.arange(76.0, 126.0, 2.0) if strikes is None else np.array(strikes, dtype=float)
    ex = DAY + pd.Timedelta(days=days, hours=15)
    t = (ex - cut).total_seconds() / rm.YEAR
    d1 = np.log(forward / strikes) / (vol * np.sqrt(t)) + vol * np.sqrt(t) / 2
    d2 = d1 - vol * np.sqrt(t)
    c = np.exp(-rate * t) * (forward * ndtr(d1) - strikes * ndtr(d2))
    p = np.exp(-rate * t) * (strikes * ndtr(-d2) - forward * ndtr(-d1))
    out = []
    for side, price in [("C", c), ("P", p)]:
        out.append(
            pd.DataFrame(
                {
                    "product": "510050",
                    "expiry": ex,
                    "cp": side,
                    "strike": strikes,
                    "asof": cut,
                    "quote_time": cut,
                    "bid": price,
                    "ask": price,
                    "volume": 1,
                    "last": price,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def independent_total_and_skew(b):
    book = b.pivot(index="strike", columns="cp", values="last")
    ks = book.index.to_numpy()
    t = (b.expiry.iloc[0] - b["asof"].iloc[0]).total_seconds() / rm.YEAR
    s = (book.C - book.P).abs().idxmin()
    f = s + np.exp(0.02 * t) * (book.loc[s, "C"] - book.loc[s, "P"])
    k0 = max(k for k in ks if k < f)
    a2 = []
    a3 = []
    weights = []
    for i, k in enumerate(ks):
        width = ks[1] - k if i == 0 else k - ks[-2] if i == len(ks) - 1 else (ks[i + 1] - ks[i - 1]) / 2
        q = book.loc[k, "P"] if k < k0 else book.loc[k, "C"] if k > k0 else book.loc[k].mean()
        a = np.exp(0.02 * t) * q * width / k**2
        l = np.log(k / f)
        weights.append(a)
        a2.append(2 * (1 - l) * a)
        a3.append(3 * (2 * l - l * l) * a)
    z = np.log(k0 / f)
    u = f / k0 - 1
    p1 = -sum(weights) + z + u
    p2 = sum(a2) + 2 * z * u + z * z / 2
    p3 = sum(a3) + z * z * (z + 3 * u)
    skew = (p3 - 3 * p1 * p2 + 2 * p1**3) / (p2 - p1 * p1) ** 1.5
    return 2 * sum(weights) - u * u, skew, t


class TestRisk(unittest.TestCase):
    def test_price_rules_and_circuit(self):
        cases = [
            (9, 11, 2, 10, 8, "T", 0, 10, "last_in_spread"),
            (9, 11, 2, 13, 8, "T", 0, 10, "mid_outside"),
            (9, 0, 2, 8, 7, "T", 0, 9, "bid_last"),
            (0, 11, 2, 12, 7, "T", 0, 11, "ask_last"),
            (0, 0, 2, 12, 7, "T", 0, 12, "last_only"),
            (9, 11, 0, 99, 7, "T", 0, 10, "mid_no_trade"),
            (9, 0, 0, 99, 10, "T", 0, 10, "bid_settle"),
            (0, 11, 0, 99, 10, "T", 0, 10, "ask_settle"),
            (0, 0, 0, 99, 10, "T", 0, 10, "settle_only"),
            (0, 0, 0, 99, 10, "V0", 12, 12, "auction"),
            (0, 0, 0, 99, 10, "V0", 0, 10, "pre_halt"),
        ]
        frame = pd.DataFrame(
            [c[:7] for c in cases],
            columns=["bid", "ask", "volume", "last", "pre_settle", "phase", "auction_price"],
        )
        frame = frame.assign(
            asof=pd.date_range(CUT, periods=len(frame), freq="s"),
            product="510050",
            cp="C",
            strike=100,
            expiry="2026-07-01",
        )
        r = rm.marks(frame)
        np.testing.assert_allclose(r.mark, [c[-2] for c in cases])
        self.assertEqual([rm.SOURCES[s] for s in r.source], [c[-1] for c in cases])
        new_day = frame.iloc[[-1]].copy()
        new_day["asof"] += pd.Timedelta(days=1)
        self.assertTrue(np.isnan(rm.marks(pd.concat([frame, new_day])).iloc[-1].mark))
        unknown = frame.iloc[[0]].drop(columns="volume")
        with self.assertRaises(ValueError):
            rm.marks(unknown)
        self.assertEqual(rm.SOURCES[rm.marks(unknown, True).source.iat[0]], "quote_only")

    def test_tenor_boundaries(self):
        def ex(n):
            return DAY + pd.Timedelta(days=n, hours=15)

        self.assertEqual(rm.choose_terms([ex(0), ex(7)], DAY)[2], "no_eligible_month")
        self.assertEqual(rm.choose_terms([ex(7), ex(8), ex(35)], DAY), (ex(8), ex(35), "interpolated"))
        self.assertEqual(rm.choose_terms([ex(30), ex(60)], DAY), (ex(30), None, "single_near"))
        self.assertEqual(rm.choose_terms([ex(20)], DAY)[2], "missing_30d_bracket")

    def test_independent_official_variance_and_moments(self):
        a, b = chain(CUT, 18, 0.23), chain(CUT, 46, 0.31)
        res, diag = rm.calculate_risk_metrics(pd.concat([a, b]), return_details=True)
        va, sa, ta = independent_total_and_skew(a)
        vb, sb, tb = independent_total_and_skew(b)
        w = (tb - 30 / 365) / (tb - ta)
        self.assertAlmostEqual(res.vix.iat[0], 100 * np.sqrt((w * va + (1 - w) * vb) * 365 / 30), places=10)
        self.assertAlmostEqual(res.moment_skew.iat[0], 100 - 10 * (w * sa + (1 - w) * sb), places=9)
        self.assertAlmostEqual(res.delta_skew.iat[0], 100, places=9)
        self.assertTrue((diag.k0 < diag.forward).all())
        out = rm.calculate_risk_metrics(b)
        self.assertAlmostEqual(out.vix.iat[0], 100 * np.sqrt(vb / tb), places=10)
        self.assertEqual(out.term_method.iat[0], "single_near")

    def test_prefix_invariance_and_late_quote(self):
        a = chain(CUT, 45)
        late = chain(CUT + pd.Timedelta(minutes=1), 20)
        orig = rm.calculate_risk_metrics(a)
        full = rm.calculate_risk_metrics(pd.concat([late, a]).sample(frac=1, random_state=8))
        pd.testing.assert_frame_equal(full.iloc[:1].reset_index(drop=True), orig)
        bad = a.copy()
        bad["quote_time"] += pd.Timedelta(seconds=1)
        with self.assertRaises(ValueError):
            rm.calculate_risk_metrics(bad)

    def test_closing_watermark_and_stale_minutes(self):
        a = chain(CUT, 45)
        self.assertTrue(rm.calculate_risk_metrics(a, frequency="minute").empty)
        ends = [CUT.floor("min") + pd.Timedelta(minutes=i) for i in [1, 2]]
        day2 = a.iloc[:1].copy()
        day2["asof"] += pd.Timedelta(days=1)
        b = pd.concat([a, day2])
        r = rm.calculate_risk_metrics(
            b, frequency="minute", minute_ends=ends + [ends[0] + pd.Timedelta(days=1)], carry_minutes=2
        )
        self.assertEqual(r.vix_valid_samples.tolist(), [6, 0, 0])
        self.assertTrue(np.isnan(r.vix_real.iat[1]))
        self.assertEqual(r.vix.iat[0], r.vix.iat[1])
        self.assertTrue(np.isnan(r.vix.iat[2]))
        self.assertEqual(r.vix_source_minute.iat[1], ends[0])
        late = a.copy()
        late["asof"] = CUT.floor("min") + pd.Timedelta(seconds=40)
        late["quote_time"] = late["asof"]
        part = rm.calculate_risk_metrics(late, frequency="minute", minute_ends=ends[:1])
        self.assertEqual(part.vix_valid_samples.iat[0], 3)
        self.assertTrue(np.isnan(part.vix.iat[0]))

    def test_rate_curve_asof(self):
        a = chain(CUT, 45)
        rates = pd.DataFrame(
            {
                "expiry": [a.expiry.iat[0]] * 2,
                "available_at": [CUT, CUT + pd.Timedelta(hours=1)],
                "rate": [0.02, 0.08],
            }
        )
        r = rm.calculate_risk_metrics(a, rates=rates)
        self.assertAlmostEqual(r.vix.iat[0], rm.calculate_risk_metrics(a).vix.iat[0])
        r = rm.calculate_risk_metrics(a, rates=rates.iloc[1:])
        self.assertEqual(r.vix_status.iat[0], "near/missing_rate")

    def test_age_limit_and_forward_pair(self):
        a = chain(CUT, 45)
        wing = a[a.cp.eq("P") & a.strike.eq(84)].copy()
        wing["asof"] = CUT + pd.Timedelta(seconds=90)
        wing["quote_time"] = wing["asof"]
        only_wing = rm.calculate_risk_metrics(pd.concat([a, wing]))
        self.assertEqual(only_wing.vix_status.iat[-1], "near/stale_forward_pair")
        recent = a[a.strike.eq(100)].copy()
        recent["asof"] = wing["asof"].iat[0]
        recent["quote_time"] = recent["asof"]
        events = pd.concat([a, recent])
        bounded = rm.calculate_risk_metrics(events)
        self.assertTrue(np.isfinite(bounded.vix.iat[-1]))
        self.assertEqual(bounded.oldest_mark_seconds.iat[-1], 90)
        short = rm.calculate_risk_metrics(events, max_book_age_seconds=30)
        self.assertTrue(np.isnan(short.vix.iat[-1]))

    def test_virtual_strikes_do_not_manufacture_skew(self):
        a = chain(CUT, 45, forward=99.0, strikes=np.arange(100.0, 116.0, 2.0))
        r, d = rm.calculate_risk_metrics(a, return_details=True)
        self.assertTrue(np.isfinite(r.vix.iat[0]))
        self.assertEqual(d.virtual_strikes.iat[0], 2)
        self.assertTrue(np.isnan(r.moment_skew.iat[0]) and np.isnan(r.delta_skew.iat[0]))
        strict = rm.calculate_risk_metrics(a, quality=Quality(max_virtual_strikes=0))
        self.assertTrue(np.isnan(strict.vix.iat[0]))
        far = chain(CUT, 45, forward=91.0, strikes=np.arange(100.0, 116.0, 2.0))
        self.assertTrue(np.isnan(rm.calculate_risk_metrics(far).vix.iat[0]))

    def test_moment_and_delta_quality(self):
        a = chain(CUT, 45)
        raw = a.pivot(index="strike", columns="cp", values="last")
        k = raw.index.to_numpy()
        t = np.array([(a.expiry.iat[0] - CUT).total_seconds() / rm.YEAR])
        out = evaluate_term(
            k,
            raw.C.to_numpy()[None, :],
            raw.P.to_numpy()[None, :],
            t,
            np.array([0.02]),
            Quality(min_variance_ratio=0.99999, max_delta_gap=0.00001),
        )
        self.assertGreater(out["moment_variance"][0], 0)
        self.assertEqual(out["moment_skew_status"][0], "unstable_moment")
        self.assertEqual(out["delta_skew_status"][0], "delta_unbracketed")
        self.assertTrue(np.isfinite(out["total_variance"][0]))
        # An exactly ATM strike is sufficient although the next call is absent.
        a.loc[a.cp.eq("C") & a.strike.eq(102), ["bid", "ask", "last"]] = np.nan
        r = rm.calculate_risk_metrics(a, quality=Quality(max_delta_gap=0.5))
        self.assertAlmostEqual(r.delta_skew.iat[0], 100, places=9)
