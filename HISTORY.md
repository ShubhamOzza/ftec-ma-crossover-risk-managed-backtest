# Research log

One entry per commit, mistakes included.

## 1. First Python version (August 2026, commit 348378b)

I wrote the homework up in Python with yfinance. The script downloaded daily bars for TQQQ and SQQQ from November
2024 to early January 2026, computed the 5-day and 9-day moving averages of the close, and walked through 2025 one day
at a time: fill yesterday's signals at today's open with $200 each, close any lot at today's close once it is up 15%,
down 8% or ten days old, and value the portfolio at the close. Both funds shared one $1,000 cash pool. The year ended
at $956.65 (-4.33%), with a monthly Sharpe ratio of -0.23, an expected monthly return of -0.36%, a daily standard
deviation of 0.61%, and a chance of a 10% monthly loss of 0.0001 from an i.i.d. bootstrap of the daily returns.

What I did not see then. For the chart of one signal it took the first TQQQ signal of 2025 and described it as a clean
crossover, while its own table showed the 5-day average back below the 9-day one the next day. The 0.0001 was one
simulated month in 20,000. There was no baseline: T-bills earned about 4% in 2025 and most of the money sat in cash.
The exits were reasoned, never tested. This version is kept in `original_python/`.

## 2. Inputs recorded, extension pre-registered (30 December 2026, commit b8e918c)

Before writing any new code I put the homework's inputs (the two funds, 2025, the 5/9 crossover, $1,000 and $200 a
signal) and the first version's exits in `config.yaml`, labelled as recorded after submission. Then I wrote nine claims
for the extension with a pass mark each and marked whether the first version had already shown me the answer. Three
had: c1 (the chosen signal reverses), c2 (SQQQ loses, TQQQ wins) and c4 (the Sharpe interval includes zero). The other
six are blind. `docs/proposal.md` lists what I planned to add: the course's Sharpe ratio with an interval, baselines,
random entries, how often signals reverse, the tail probability five ways, the rule on every year from 2011 to 2024,
a grid of exits chosen on those years and tested on 2025, and exits on the day's high and low. In the same commit the
first version moved to `original_python/` and its Word write-up became `original_python/report.md`.

## 3. Rebuild, baselines, history and the exit test (30 December 2026)

First the cross-check. On the first version's own saved prices my code reproduces its daily portfolio values to 3e-13
dollars, every trade's profit or loss, and its seven answers to the rounding it printed, including the bootstrap's
random stream. A fresh download gives the same 2025 prices, with a largest gap of zero.

Results. The rule ends below T-bills ($956.65 against $1,041.15) and inside the 5-95% band of 5,000 random-entry
paths. The chosen signal is one of only 4 of 2025's 30 signals that reverse within three days. Over 2011-2024 the rule
loses money in 9 of 14 years, trails QQQ in 13, and has no month worse than -10% in 168. Exits chosen on 2011-2024
(15%, -20%, 20 days) earn +3.0% in 2025 against the first version's -4.3%, so c8 fails; the training and test rankings
agree (Spearman 0.62), and wide stops do best. Intraday exits change the year by -0.75 points. Eight of nine claims
hold, five of the six blind ones.

Mistakes and changes after the results existed:

* YAML read the year's dates as date objects, and my first run failed on slicing a date as a string.
* The first drafts of the figures had legend swatches in the wrong colour, the grid drawn over the bars, crowded labels
  and a "-0%" tick. Fixed and checked by eye.
* My first draft of the notebook said that SMA5 fell "more slowly" in the days before the signal, that SQQQ's trades
  paid in 2022, that the best exits win by riding TQQQ's drift, and that both funds had split. I had checked none of
  these. The first now covers only the signal day, where the numbers show it; the others are gone, and the grid's mean
  year by stop width is stored and quoted instead. It also wrote "lost $-63.40" and "-0.107 below"; the text now uses
  stored absolute values.
* I stored a few extra numbers so the documents can quote them (the T-bill average over the history, the year the
  rule beat QQQ, the grid's means by setting, the rule-of-three bound and the stop arithmetic for question 7, the
  exit counts under names without spaces). No method or pass mark changed.
* The first version's script and report spelled my surname wrong in the author line. I corrected the name; nothing
  else in `original_python/` changed.

The first version's README and my LinkedIn draft are archived locally and not in the repo. The daily price panel is
written to `reports/` locally and not committed, since Yahoo's prices are not mine to redistribute. The first
version's saved price file was already public from the initial commit and stays, because the cross-check runs on it.

## 4. Dollar amounts no longer read as math (31 December 2026)

Jupyter and GitHub's notebook viewer read two dollar amounts in the same paragraph as the two ends of a formula,
so the words between them came out in math italics with the spaces gone. `tools/make_notebook.py` now writes each
amount with an escaped sign (`\$`), leaving code and any paragraph with real math alone. Only the markdown text
changed; the code cells and their outputs are the ones already executed, and `--check` still passes.
