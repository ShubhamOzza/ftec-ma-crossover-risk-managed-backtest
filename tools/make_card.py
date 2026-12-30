"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from the stored history: the rule's return in each calendar year
from the first history year to 2025, 2025 in its own colour, around a zero line. The card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

TITLE = "Does a 5/9-Day Moving-Average Crossover on TQQQ and SQQQ Make Money Once Each Trade Has an Exit?"
DESC = ("A FinTech homework rebuilt with baselines and a history. With a {{config.homework.take_profit:.0%}} take profit, "
        "{{config.homework.stop_loss:.0%}} stop and {{config.homework.max_hold_days}}-day hold, $1,000 becomes "
        "${{results.backtest.ending_value:,.2f}} in 2025, below T-bills' ${{results.baselines.tbills:,.2f}} and inside "
        "the band of random entry days. From {{results.history.first_year}} to {{results.history.last_year}} the rule "
        "loses money in {{results.history.n_years_losing}} of {{results.history.n_years}} years; exits tuned on those "
        "years earn {{results.grid.chosen_2025:+.1%}} in 2025.")


def thumb(ctx: dict) -> str:
    r = ctx["results"]
    years = {y: v["rule"] for y, v in r["history"]["by_year"].items()}
    years["2025"] = r["backtest"]["total_return"]
    ys = sorted(years)
    top = max(abs(v) for v in years.values())
    x0, x1, mid, half = 18, 302, 88, 54
    w = (x1 - x0) / len(ys)
    out = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
           '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
           f'text-anchor="middle">THE RULE EACH YEAR, {ys[0]}-{ys[-1]}</text>']
    for i, y in enumerate(ys):
        v = years[y]
        hgt = abs(v) / top * half
        ytop = mid - hgt if v > 0 else mid
        colour = "#f47230" if y == "2025" else "#257de0"
        out.append(f'<rect x="{x0 + i * w + 2:.1f}" y="{ytop:.1f}" width="{w - 4:.1f}" height="{max(hgt, 0.8):.1f}" rx="2" fill="{colour}"/>')
    out.append(f'<line x1="{x0}" y1="{mid}" x2="{x1}" y2="{mid}" stroke="#9aa5b1" stroke-width="0.8"/>')
    for i, y in enumerate(ys):
        if i in (0, len(ys) - 1):
            out.append(f'<text x="{x0 + i * w + w / 2:.1f}" y="154" font-family="IBM Plex Mono,monospace" font-size="8" '
                       f'fill="rgba(20,30,20,.6)" text-anchor="middle">{y}</text>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project", "title": TITLE, "desc": render_text(DESC, ctx),
            "stack": ["Python", "pandas", "Backtesting", "Bootstrap", "yfinance"],
            "page": "projects/ma-crossover-tqqq-sqqq.html", "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
