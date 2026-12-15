import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Generate a simulated example panel.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--segments", type=int, default=160)
    ap.add_argument("--treated", type=int, default=80)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--months", type=int, default=60)
    ap.add_argument("--seed", type=int, default=733010)
    a = ap.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        ap.error("Output already exists. Choose a new path to avoid overwriting a workbook.")
    if not 2 <= a.treated <= a.segments - 2 or a.months < 48:
        ap.error("Require at least two segments per group and 48 months.")
    rng = np.random.default_rng(a.seed)
    n = a.segments
    dates = pd.date_range(a.start, periods=a.months, freq="MS")
    ids = [f"DEMO{i + 1:04d}" for i in range(n)]
    treated = np.r_[np.ones(a.treated, dtype=int), np.zeros(n - a.treated, dtype=int)]
    aadt = rng.integers(1500, 9000, n)
    length = rng.integers(200, 1500, n)
    width = rng.choice([3.0, 3.5, 3.75], n)
    cls = rng.choice(["二级", "三级", "四级"], n)
    flags = rng.integers(0, 2, (n, 6))
    flags[treated == 0] = 0
    for i in np.flatnonzero((treated == 1) & (flags.sum(axis=1) == 0)):
        flags[i, rng.integers(0, 6)] = 1
    effective = [dates[int(k)] for k in rng.integers(18, len(dates) - 18, a.treated)] + [pd.NaT] * (
        n - a.treated
    )
    start = [
        e - pd.DateOffset(months=int(rng.integers(1, 4))) if pd.notna(e) else pd.NaT for e in effective
    ]
    end = [e - pd.DateOffset(months=1) if pd.notna(e) else pd.NaT for e in effective]
    cost = np.where(treated == 1, rng.uniform(10000, 150000, n).round(2), 0)
    categories = [
        "Warning",
        "Guidance",
        "Speed management",
        "Drainage",
        "Visibility",
        "Roadside protection",
    ]
    bundles = [", ".join(name for name, flag in zip(categories, row) if flag) or None for row in flags]
    b = pd.DataFrame(
        {
            "路段编号": ids,
            "原始道路等级": cls,
            "路段长度_米": length,
            "单车道宽度_米": width,
            "年平均日交通量": aadt,
            "处理组标记": treated,
            "干预生效月份": effective,
            "干预开始日期": start,
            "干预结束日期": end,
            "工程费用_元": cost,
            "原始治理措施": bundles,
        }
    )
    for j, name in enumerate(["警示信息", "视觉诱导", "速度管理", "路面排水", "视距改善", "路侧防护"]):
        b[name] = flags[:, j]
    b.loc[
        ~b["处理组标记"].eq(1),
        ["工程费用_元", "警示信息", "视觉诱导", "速度管理", "路面排水", "视距改善", "路侧防护"],
    ] = np.nan
    rows = []
    speed0 = rng.uniform(40, 65, n)
    for i, sid in enumerate(ids):
        for j, date in enumerate(dates):
            e = effective[i]
            event = (date.year - e.year) * 12 + date.month - e.month if pd.notna(e) else np.nan
            D = int(treated[i] and event >= 0)
            h = max(0, event) if D else 0
            exposure = aadt[i] * length[i] / 1000 * date.days_in_month
            mu = exposure / 1000000.0 * 0.65 * np.exp(0.1 * np.sin(2 * np.pi * j / 12) - 0.35 * D)
            y = int(rng.negative_binomial(1.5, 1.5 / (1.5 + mu)))
            fatal, injury, minor = rng.multinomial(y, [0.03, 0.3, 0.67])
            rows.append(
                {
                    "路段编号": sid,
                    "年份": date.year,
                    "月份": date.month,
                    "日历月份": date,
                    "干预后标记": D,
                    "干预后月数": h,
                    "事件时间_相对月份": event,
                    "月度总事故数_最终": y,
                    "月度交通暴露量": exposure,
                    "第85百分位速度": speed0[i] + rng.normal(0, 2) - 0.5 * D,
                    "死亡事故数": fatal,
                    "伤人事故数": injury,
                    "轻微事故数": minor,
                }
            )
    p = pd.DataFrame(rows)
    with pd.ExcelWriter(a.output, engine="openpyxl") as w:
        w.book.properties.title = "Synthetic segment and monthly records"
        b.to_excel(w, sheet_name="路段基础数据", index=False)
        p.to_excel(w, sheet_name="月度面板数据", index=False)


if __name__ == "__main__":
    main()
