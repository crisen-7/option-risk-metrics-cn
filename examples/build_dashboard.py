"""Generate all 12 minute series and a GitHub-renderable SVG from synthetic quotes."""
from pathlib import Path
import sys
from html import escape

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_metrics import calculate_risk_metrics, YEAR, SLOTS

PRODUCTS = {
    "510050": "上证50ETF", "510300": "沪深300ETF（沪）", "510500": "中证500ETF（沪）",
    "588000": "科创50ETF", "588080": "科创板50ETF", "159901": "深证100ETF",
    "159915": "创业板ETF", "159919": "沪深300ETF（深）", "159922": "中证500ETF（深）",
    "IO": "沪深300股指期权", "HO": "上证50股指期权", "MO": "中证1000股指期权",
}
FIELDS = {
    "vix": ("VIX · 隐含波动率（%）", "#087B9B"),
    "moment_skew": ("三阶矩偏度", "#7456A3"),
    "delta_skew": ("25Δ 隐波偏度", "#BF581C"),
}
DAY = pd.Timestamp("2026-06-01")
N = 24


def make_quotes():
    strikes = np.arange(60.0, 144.0, 2.0)
    rows = []
    for i, product in enumerate(PRODUCTS):
        for minute in range(N):
            pulse = 0.7 * np.sin(minute / 4 + i * 0.31) + 0.3 * np.cos(minute / 2.4 - i * 0.3)
            for slot in SLOTS:
                cut = DAY + pd.Timedelta(hours=9, minutes=30+minute, seconds=int(slot))
                for days, term_shift in [(18, 0.0), (46, 0.015)]:
                    expiry = DAY + pd.Timedelta(days=days, hours=15)
                    t = (expiry - cut).total_seconds() / YEAR
                    forward = 100.0
                    k = np.log(strikes / forward)
                    vol = 0.17 + i * 0.011 + term_shift + 0.018 * pulse
                    tilt = -0.075 + 0.044 * np.cos(minute / 6 - i * 0.42)
                    width = (vol + tilt*k + 0.15*k*k) * np.sqrt(t)
                    d1 = -k / width + width / 2
                    d2 = d1 - width
                    disc = np.exp(-0.02*t)
                    for cp, values in [("C", disc*(forward*ndtr(d1)-strikes*ndtr(d2))),
                                       ("P", disc*(strikes*ndtr(-d2)-forward*ndtr(-d1)))]:
                        for strike, value in zip(strikes, values):
                            rows.append((product, expiry, cp, strike, cut, cut, value, value, 1, value))
    return pd.DataFrame(rows,columns="product expiry cp strike asof quote_time bid ask volume last".split())


def render(data):
    w, h = 1060, 945
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
         '<title>十二品种期权风险指标｜合成数据演示</title>',
         '<desc>十二行对应十二种金融期权；三列展示 VIX、三阶矩偏度、25Δ 隐波偏度。所有输入均为合成报价。</desc>',
         '<rect width="100%" height="100%" rx="14" fill="#f4f7fb"/>',
         '<style>text{font-family:"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;fill:#172d43}</style>']
    def txt(x,y,t,size,weight=400):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(t)}</text>')
    txt(28, 45, "十二品种期权风险指标", 32, 700)
    txt(28, 77, "合成数据演示 · 北京时间 09:31–09:54 · 每列统一纵轴，便于同指标跨品种对照", 15)
    ranges = {}
    for j, (key,(label,color)) in enumerate(FIELDS.items()):
        xx = 210 + 278*j
        lo, hi = data[key].min(),data[key].max()
        padding = (hi-lo)*.09
        ranges[key] = (lo-padding,hi+padding)
        txt(xx, 120, label, 19, 700)
        txt(xx, 144, f"统一纵轴：{lo-padding:.1f} – {hi+padding:.1f}", 12)
    for i, (product,name) in enumerate(PRODUCTS.items()):
        g=data[data["product"].eq(product)].sort_values("minute")
        y=158+61*i
        s.append(f'<rect x="22" y="{y}" width="1015" height="55" rx="6" fill="#ffffff"/>')
        txt(35,y+22,product,15,700)
        txt(35,y+42,name,13)
        for j,(key,(_,color)) in enumerate(FIELDS.items()):
            xx = 210+278*j
            lo,hi=ranges[key]
            xx1=xx+190
            s.append(f'<path d="M{xx},{y+17}H{xx1} M{xx},{y+41}H{xx1}" stroke="#e3eaf1" fill="none"/>')
            xy=[(xx+190*z/max(1,len(g)-1), y+43-30*(v-lo)/(hi-lo)) for z,v in enumerate(g[key])]
            pts=" ".join(f"{x:.2f},{yy:.2f}" for x,yy in xy if np.isfinite(yy))
            s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>')
            txt(xx+199,y+30,f"{g[key].iloc[-1]:.2f}",14,700)
    txt(28,919,"每格右侧为最后一分钟的读数。仅演示计算和诊断流程，不代表真实行情或交易表现。",13)
    s.append("</svg>")
    return "\n".join(s)+"\n"


if __name__ == "__main__":
    data = calculate_risk_metrics(make_quotes(), frequency="minute").rename(columns={"asof": "minute"})
    assert len(data) == len(PRODUCTS)*N and set(data["product"]) == set(PRODUCTS)
    assert data[list(FIELDS)].notna().all().all(), data[list(FIELDS)].isna().sum().to_dict()
    out = ROOT/"docs"
    (out/"risk-dashboard.svg").write_text(render(data), encoding="utf-8")
    data[["product","minute",*FIELDS]].to_csv(out/"dashboard-demo.csv",index=False,float_format="%.7f")
    print(f"{len(PRODUCTS)} products × {N} minutes; all 3 metrics available.")
