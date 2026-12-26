# Can machine learning pick winning stocks?

*I built this with AI help to learn quantitative research, a field I'd never touched before.*

[Paper: in progress](paper/)

From 2013 to November 2026, machine learning showed no sign of knowing which S&P 500 stocks would
rise the most, but it could tell which ones would swing the most, a little better than a simple
guess.

<img src="docs/main.png" width="600" alt="Four bar charts of S&P 500 stocks, sorted by the model into five equal groups. Picking winners, from the group it liked least to the one it liked most: 16, 12, 11, 12 and 12% a year in 2013 to 2023, and 15, 15, 14, 10 and 13% in 2024 to November 2026, so its favourites did no better. Spotting danger, from the least to the most feared: swings of 19, 22, 25, 29 and 40%, then 19, 24, 28, 33 and 46%, so the stocks it feared most swung most.">

## Three findings

The model in the picture is ridge. It takes measures of each stock's price and trading over the last
year, gives each one a weight and adds them up. A second model, LightGBM, combines many small decision
trees, and its results lead to the same conclusions.

1. **The model ranks next month's danger a little better than the simple guesses do.** Danger means
   big moves, up or down, not only falls. On a scale where 0 is guessing and 1 is a perfect order,
   the model scored 0.70 in 2013 to 2023 and 0.72 in 2024 to November 2026. Guessing that every
   stock will be as wild as it was last year already scores 0.65 and 0.68, and a simple version of
   the standard formula from textbooks (HAR) scores 0.66 and 0.69. Most of the model's lead comes
   from seeing more information, the stock's swing in each of the last 12 months, and not from
   machine learning itself.

2. **Picking winners in the S&P 500 fails: neither model shows skill of its own.** After
   trading costs, ridge earned 8.1% a year in 2013 to 2023 and 8.0% in 2024 to November 2026. Owning
   every stock equally earned 12.2% and 13.3%. On the same scale from 0 to 1, ridge scored 0.00 both
   times, and trading cost it about 3 points a year. Of 1,000 pickers who drew their stocks at
   random, it beat only 118 before costs, and LightGBM beat 10. From 2016 to November 2026, both
   models also got to see each company's profit, growth and debt, and there is no sign that it helped.

3. **Picking winners among industries worked from 1950 to 1999. Since then, the edge is gone.** Every
   month, ridge ranked up to 49 groups of US companies. In those 50 years, the ten it liked most
   earned 17.4% a year after costs, against 14.4% for the ten that had risen most over six months
   (momentum) and 12.9% for owning every group equally. That shows that the method works, not that
   anyone could have got rich: trading cost far more back then, and nobody could easily buy a whole
   industry. It did not take machine learning either: picking the ten that had risen most over 12
   months earned 17.8%, and that simple rule earned as much as ridge, although it ranked the groups
   slightly worse. From 2000 to October 2026, ridge earned 9.2%, against 10.1% for six-month momentum
   and 10.2% for every group equally. "Gone" means that there is no proof of an edge any more. A faint
   pattern may remain, but it did not pay after costs.

The newest years of each test were run only once, after all the rules were fixed. For danger and for
company financials, 2024 to 2026 had been used once before, for the models that pick winners from prices
and trading alone.

## Try it in about a minute

The demo repeats the first half of the third finding on your own computer. It needs Python 3.11 or
newer, and no keys:

    git clone https://github.com/JTamag/ml-vs-momentum
    cd ml-vs-momentum
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python demo.py

It downloads two free files (about 4 MB) from Kenneth French's website, runs ridge on 1950 to 1999
with the same code as the saved run, prints the verdict and draws
[this staircase](docs/winners_1950_1999.png) in `figures/demo.png`. Those files are corrected from
time to time, so your numbers can differ a little from the saved ones. The years since 2000 were for
one run only, so the demo does not run them again: it shows their saved result.

## The results in detail

**How to read the tables**
- **Yearly return:** the average growth a year, after trading costs of 0.2% on everything bought or
  sold (20 bps per side).
- **Sharpe:** the yearly return on top of cash, divided by how much that return swings. Higher is
  better.
- **Worst fall:** the deepest drop from a high point.
- **[Range]:** how far luck could move the number (a 90% range). If it includes zero, luck could
  explain the difference.
- **Score:** the rank correlation between a model's order and what happened next, each month,
  averaged. 0 is guessing and 1 is a perfect order.

**The rules were fixed before the runs.** A model that picks winners counts as better only if its
Sharpe after costs beats both equal weight and momentum, with both 90% ranges fully above zero. A
danger model beats a simple guess only if the range of the difference in score is fully above zero.

### 1. Danger among S&P 500 stocks, 2013 to November 2026

Every month, the model ranks the stocks by how much their prices will swing over the next month. It
is ridge with 22 inputs: the ten listed under [the method](#the-method), and the stock's swing in
each of the last 12 months. Two simple guesses are scored beside it: that each stock will swing as
much as it did over the last year, and a simple version of the standard formula, called HAR in
textbooks, which weighs its swings over the last 5, 21, 63 and 252 trading days. HAR learns its
weights in the same way as the model, but it sees 4 numbers for each stock instead of 22.

| Score | 2013 to 2023 | 2024 to November 2026 |
|---|---:|---:|
| **The model** | 0.701 | 0.724 |
| Simple guess: as wild as last year | 0.647 | 0.679 |
| Simple guess: the standard formula (HAR) | 0.665 | 0.687 |
| The model minus last year | +0.054 [+0.048, +0.061] | +0.044 [+0.036, +0.054] |
| The model minus the standard formula | +0.036 [+0.031, +0.041] | +0.037 [+0.029, +0.045] |
| Also tried: ridge with only the ten inputs | 0.664 | 0.684 |
| Also tried: LightGBM with the 22 inputs | 0.708 | 0.732 |

- **The win is small, but steady.** All four ranges are fully above zero. The simple guesses already
  see most of the danger, so it does not take machine learning to see it.
- **Most of the win comes from more information.** With only the ten inputs, ridge did no better than
  HAR, so its lead comes from the last 12 monthly swings. LightGBM sees the same 22 inputs as ridge
  and scored only a little higher: +0.007 [+0.005, +0.009] in 2013 to 2023 and +0.008 [+0.006, +0.010]
  in 2024 to November 2026. This comparison was made after the results were known.
- **The real test is 2024 to November 2026, run once.** Quick checks had already looked at danger in
  2013 to 2023. The newest years had been used once before, for the models that pick winners.
- **What danger looked like.** Of the fifth it feared most, 3.6% fell by 20% or more in a month in
  2013 to 2023, against 0.4% of the fifth it feared least. In 2024 to November 2026, it was 4.8%
  against 0.2%.
- **What it feared last.** On 30 November 2026, the ten stocks it expected to swing most were Sandisk,
  Marvell Technology, Lumentum, Intel, Ciena, Micron Technology, Bloom Energy, Western Digital,
  Corning and Seagate Technology. This is not scored, because December was not over.
- **Stocks swing again every third month.** Beyond a stock's usual swing, the months 3, 6, 9 and 12
  before say more about the next month than the months around them. Companies report their results every
  three months, and the test below the picture asks whether that is the reason.

<img src="docs/three_month_pattern.png" width="480" alt="Twelve bars, one for each of the last 12 months: how much that month tells about next month's swing. The bars for 3, 6, 9 and 12 months before stand out.">

**Do the quarterly reports explain that pattern?** (`report_days.py`, experiment 14: exploratory, on
years already used.) The possible answers were worded before the run, and all 165 months together
decided between them:
- **"The three-month pattern comes from the companies' own quarterly reports."** The size of the pattern
  is how much closer the months 3, 6, 9 and 12 before are tied to the next month than the months between
  them. Leaving out the report days (the day of each announcement and the trading day after it) takes
  away 93% of it. Leaving out two other days instead takes nothing away.
- **"Told about the reports, the standard formula makes up 78% of ridge's lead."** Told whether a report
  is due next month, HAR gains +0.018 [+0.016, +0.020]. Told also how much the stock usually swings in
  such a month (one with a report, or one without), it gains +0.029 [+0.026, +0.031]. Before rounding,
  that is 78% of the model's lead over HAR, +0.036 [+0.032, +0.041]. The model still scores +0.008
  [+0.005, +0.011] more.

| | All 165 months | 2013 to 2023 | 2024 to November 2026 |
|---|---:|---:|---:|
| Size of the pattern, all days | 0.107 | 0.106 | 0.110 |
| Size without the report days | 0.007 | 0.008 | 0.002 |
| Size without two other days (ten trading days earlier) | 0.108 | 0.108 | 0.111 |
| Score of the standard formula (HAR) | 0.669 | 0.665 | 0.687 |
| HAR, told whether a report is due next month | 0.688 | 0.683 | 0.706 |
| HAR, told that and how much the stock usually swings in such a month | 0.698 | 0.693 | 0.716 |
| **The model** | 0.706 | 0.701 | 0.724 |

### 2. Winners among S&P 500 stocks, 2013 to November 2026

This was the project's first question: after realistic costs, does a model that ranks stocks beat
simple momentum (buying the stocks that rose most lately) and owning every stock equally? **There is
no evidence that it does.** Each model did worse than either of them, in 2013 to 2023 and again in a
final check on 2024 to 2026 that was run once.

**January 2013 to December 2023** (models retrained each December on earlier months only; the top 50
stocks, chosen every month):

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus equal weight | Sharpe minus momentum |
|---|---:|---:|---:|---|---|
| Ridge | 8.1% | 0.41 | -46.8% | -0.26 [-0.44, -0.10] | -0.16 [-0.48, +0.17] |
| LightGBM | 5.7% | 0.32 | -43.5% | -0.35 [-0.54, -0.20] | -0.26 [-0.59, +0.09] |
| Momentum (6 months, skipping the last) | 11.1% | 0.57 | -34.1% | -0.10 [-0.39, +0.16] | |
| Equal weight | 12.2% | 0.67 | -39.7% | | |
| S&P 500 fund (SPY) | 13.4% | 0.76 | -33.7% | | |
| Equal-weight S&P 500 fund (RSP) | 12.0% | 0.66 | -39.0% | | |

**3 January 2024 to 30 November 2026**, run once with nothing changed:

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus equal weight | Sharpe minus momentum |
|---|---:|---:|---:|---|---|
| Ridge | 8.0% | 0.26 | -20.5% | -0.37 [-0.87, +0.06] | -0.26 [-1.11, +0.55] |
| LightGBM | 8.2% | 0.28 | -22.0% | -0.35 [-0.79, +0.04] | -0.23 [-1.08, +0.59] |
| Momentum | 15.6% | 0.51 | -24.6% | -0.12 [-0.87, +0.61] | |
| Equal weight | 13.3% | 0.63 | -17.7% | | |
| S&P 500 fund (SPY) | 17.6% | 0.80 | -18.8% | | |
| Equal-weight S&P 500 fund (RSP) | 13.4% | 0.64 | -17.8% | | |

<img src="docs/ten_thousand.png" width="600" alt="Line chart of what $10,000 became after trading costs, January 2013 to November 2026: the S&P 500 $63,400, equal weight $50,900, momentum $48,300, ridge $29,300 and LightGBM $23,100.">

- **The models could not rank stocks.** Ridge scored +0.001 in 2013 to 2023 (t-statistic 0.05) and
  LightGBM +0.010 (0.97). On the months they had learned from, the 11 ridge models scored +0.037 on
  average. What they learned did not hold in new months: it was noise, or a pattern that did not last.
- **Their favourite stocks did not do best.** In 2013 to 2023, the fifth that ridge liked least
  returned the most (+15.5% a year before costs), and LightGBM's favourite fifth returned the least
  (+10.6%).
- **Costs made it worse.** The models changed about 60 to 75% of the portfolio each month, which cost
  3 to 4 points a year. Before costs they still trailed equal weight.
- **Momentum showed no edge either.** Against equal weight, its range includes zero in both periods.
- **The final check points the same way, but is not proof.** Both models trailed equal weight again,
  but over less than three years the ranges are wide and just include zero, so bad luck cannot be
  ruled out. The 2013 to 2023 ranges are fully below zero.
- **How small a gain could these tests see?** In 2013 to 2023, a gain in Sharpe of about 0.25 over
  equal weight or 0.5 over momentum would show up four times out of five. In 2024 to 2026 it would
  have to be about 0.7 or 1.25. These are estimates from the widths of the ranges above. A smaller
  real improvement could easily show up as "no evidence".

**Why the models fell behind** (`explain.py`, January 2013 to October 2026):
- **No skill of their own.** Both models held stocks that move with the market more than average, and
  leaned against recent winners. What such known habits leave unexplained is the part that could be
  skill: -1.4 points a year for ridge [-4.5, +2.0] and -2.2 for LightGBM [-5.1, +0.8]. Extra trading
  costs took another 2.8 and 3.4 points ([picture](docs/hidden_bet.png)).
- **Ridge kept the same habits.** In all 14 Decembers it learned to avoid last month's winners and
  stocks that swing a lot ([picture](docs/what_ridge_learned.png)).
- **Luck did better.** Most of 1,000 pickers, who each drew 50 random stocks every month, beat both
  models before costs. Momentum beat 960 of them. That is no proof of an edge: the pickers show the
  luck of drawing stocks, not the luck of the years.

<img src="docs/random_pickers.png" width="480" alt="The yearly returns of 1,000 random pickers, with a line for each strategy: LightGBM beat 10 of them, ridge 118 and momentum 960.">

**Do company financials help?** (`with_financials.py`, experiments 12 and 13.) So far, the models saw only
prices and trading volume. Here each one runs twice, on the same months and stocks and with the same
costs: once without and once with five figures from the reports that companies file with the SEC, the US
market regulator. They are profit and debt, both as a share of assets, the change in that profit, and the
growth in revenue and in assets. The possible headlines were worded before the runs, and both periods
gave the same one: "No sign that company financials help."

**January 2016 to December 2023** ([picture](docs/with_financials.png)):

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus the same model without them | Sharpe minus equal weight |
|---|---:|---:|---:|---|---|
| Ridge with financials | 7.3% | 0.35 | -43.8% | +0.04 [-0.07, +0.13] | -0.24 [-0.49, -0.04] |
| Ridge without them | 6.5% | 0.32 | -46.4% | | -0.27 [-0.51, -0.09] |
| LightGBM with financials | 4.6% | 0.25 | -46.7% | -0.01 [-0.15, +0.12] | -0.34 [-0.56, -0.18] |
| LightGBM without them | 4.8% | 0.25 | -47.6% | | -0.34 [-0.53, -0.17] |
| Momentum | 9.8% | 0.48 | -34.1% | | |
| Equal weight | 11.8% | 0.59 | -39.7% | | |

**3 January 2024 to 30 November 2026**, run once with nothing changed:

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus the same model without them | Sharpe minus equal weight |
|---|---:|---:|---:|---|---|
| Ridge with financials | 9.0% | 0.29 | -21.2% | +0.05 [-0.09, +0.19] | -0.33 [-0.89, +0.16] |
| Ridge without them | 7.9% | 0.25 | -23.0% | | -0.38 [-0.95, +0.12] |
| LightGBM with financials | 10.4% | 0.37 | -21.8% | -0.07 [-0.33, +0.18] | -0.26 [-0.80, +0.25] |
| LightGBM without them | 12.1% | 0.45 | -21.8% | | -0.18 [-0.76, +0.36] |
| Momentum | 15.6% | 0.51 | -24.6% | | |
| Equal weight | 13.3% | 0.63 | -17.7% | | |

<img src="docs/with_financials_2024_2026.png" width="480" alt="Four bars: what each earned above cash for every 1% of ups and downs, on S&P 500 stocks after trading costs, 2024 to November 2026. Ridge 0.25%, ridge with company financials 0.29%, momentum 0.51% and every stock equally 0.63%. A note says that the gap between the two ridges could be luck.">

- **The same answer twice.** With the financials, ridge earned a little more and LightGBM a little less, in
  both periods. Luck could explain all four gaps, and every version did worse than momentum and equal
  weight.
- **Neither model ranked the stocks any better.** In 2016 to 2023, ridge scored -0.009 with the financials
  and -0.004 without them (-0.005 [-0.013, +0.004]), and LightGBM -0.001 and +0.001 (-0.002 [-0.016,
  +0.011]). In 2024 to 2026, both ranked a little worse with them: ridge -0.003 instead of +0.011 (-0.014
  [-0.029, -0.001]) and LightGBM +0.002 instead of +0.017 (-0.015 [-0.028, -0.003]).
- **Part of ridge's small gain is cheaper trading.** The five figures change only when a new report comes
  out, so ridge traded less. In 2016 to 2023, that saved about 0.5 of the 0.9 points a year it gained.
- **How small a gain could these tests see?** A gain in Sharpe of about 0.15 in 2016 to 2023, or 0.2 in
  2024 to 2026, would show up four times out of five. A smaller one could easily look like "no sign".
- **Why the numbers differ from the tables above.** The SEC made companies file figures that a program can
  read step by step, from 2009 to 2011. So both versions learn only from the end of 2011 on, instead of
  2008, and the test starts in 2016. For LightGBM without financials, that alone turned 8.2% a year into
  12.1% on the same months of 2024 to 2026, so one number for so few years says little.
- **These years were not new.** Both periods had been used before, for the same models without financials.

### 3. Winners among industries, 1950 to October 2026

The same two models, with the same settings, rank 49 groups of US companies every month (43 of them in
1950) and hold the top ten. These prices go back much further than the stocks', so the method could
be tried on old years first. The years since 2000 stayed closed until every rule was fixed.

**January 1950 to December 1999:**

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus equal weight | Sharpe minus momentum |
|---|---:|---:|---:|---|---|
| Ridge | 17.4% | 0.93 | -39.3% | +0.28 [+0.17, +0.40] | +0.26 [+0.17, +0.35] |
| LightGBM | 16.8% | 0.87 | -38.4% | +0.22 [+0.11, +0.33] | +0.19 [+0.10, +0.29] |
| Momentum (6 months, skipping the last) | 14.4% | 0.67 | -46.8% | | |
| Equal weight | 12.9% | 0.65 | -51.7% | | |
| Tried later: momentum over 12 months | 17.8% | 0.87 | -43.3% | +0.22 [+0.10, +0.34] | +0.20 [+0.13, +0.27] |

**January 2000 to October 2026**, run once with nothing changed:

| Strategy | Yearly return | Sharpe | Worst fall | Sharpe minus equal weight | Sharpe minus momentum |
|---|---:|---:|---:|---|---|
| Ridge | 9.2% | 0.46 | -47.4% | -0.04 [-0.19, +0.11] | -0.01 [-0.14, +0.13] |
| LightGBM | 8.1% | 0.40 | -50.4% | -0.10 [-0.23, +0.03] | -0.07 [-0.21, +0.07] |
| Momentum | 10.1% | 0.47 | -59.5% | | |
| Equal weight | 10.2% | 0.50 | -57.2% | | |
| Added later: momentum over 12 months | 11.1% | 0.51 | -56.8% | +0.01 [-0.15, +0.16] | |

- **1950 to 1999: both models pass the rule.** Ridge scored +0.092 (t-statistic 8.50) and LightGBM
  +0.086 (9.01). Quick checks had already looked at these years, so they are not the real test.
- **But a simple rule kept up with them.** In 44 of the 50 years, ridge leaned most on the last 12
  months, while the momentum it beat looks back 6. So momentum got 12 months too, with the same
  groups, years and costs (experiment 11). Ridge's Sharpe is 0.06 higher [-0.01, +0.14] and LightGBM's
  is about the same [-0.08, +0.07], so luck could explain both gaps. Ridge did rank the groups a
  little better, with a score of +0.092 against +0.082 (+0.010 [+0.001, +0.020]), but not by enough to
  show in the returns. On 26 December 2026, after every other result was known, 12-month momentum was
  worked out for the years since 2000 too. There it showed no clear edge over equal weight: its Sharpe
  is 0.01 higher [-0.15, +0.16].
- **Since 2000: neither does.** The headline was worded before the run: "The edge is gone." Ridge
  scored +0.028 (t-statistic 1.72) and LightGBM +0.021 (1.49). That is still a little above zero, but
  below the t-statistic of 2 that was set before the run, so luck could explain it. Before costs,
  ridge earned 11.5% a year against 10.3% for equal weight. So a faint pattern may remain, but it did
  not pay after costs.
- **Momentum itself went flat.** Large US companies that had risen most over the last year beat those
  that had risen least by 7.7 points a year in 1927 to 1999 [+4.3, +11.0], and by only 0.8 points
  since 2000 [-5.1, +6.3].

<img src="docs/longer_momentum.png" width="480" alt="Four bars: what each earned above cash for every 1% of ups and downs, on US industries after trading costs, 1950 to 1999. Ridge 0.93%, 12-month momentum 0.87%, 6-month momentum 0.67% and every group equally 0.65%.">

<img src="docs/by_decade.png" width="480" alt="Bars of ridge's score in each decade: 0.05, 0.13, 0.12, 0.07 and 0.08 from the 1950s to the 1990s, then 0.02, 0.03 and 0.04 in the 2000s, 2010s and 2020s.">

<img src="docs/momentum_line.png" width="480" alt="A line that adds up momentum's monthly gains among large US companies: it climbs from 1927 to 1999 and is about flat since 2000.">

## How a hand-picked list flatters a strategy

The first version of this project tested top-10 momentum on 40 of today's large caps, picked
with hindsight, over 2010-2026: 20.1% a year, against 14.9% for SPY. On the companies that were
really in the S&P 500 each day, including the ones that later left, the same idea made 11.1% a
year over 2013-2023, against 13.4% for SPY. The two tests are not the same: the years differ, and
the first one held 10 stocks while the second held 50. But the list alone was already a big help:
owning those 40 stocks equally made 18.1% a year before costs. Stocks that are large today are the
ones that went up.

## The data

**Stocks.** The S&P 500 members of each day come from [fja05680/sp500](https://github.com/fja05680/sp500)
(MIT), pinned to one commit. Prices are merged from three free sources: Yahoo Finance, Tiingo
and Nasdaq's WIKI prices (which end in March 2018). 841 of the 890 companies that were members
from 2008 to 2026 have prices; most of the 49 without are companies that left in 2008-2010.
The share of member-days with no price stays within limits set in advance:

![Missing member-days by year](docs/coverage_by_year.png)

Checks on the data:
- **Our equal-weight portfolio tracks the RSP fund:** monthly correlation 0.9994 over
  2013-2023, 0.40 points a year apart before costs.
- **Our momentum tracks Kenneth French's large-company momentum portfolio:** monthly
  correlation 0.85, as expected for a portfolio built in a different way.
- **WIKI against Yahoo:** 99.65% of daily returns agree within 0.1 points.
- **Disputed days:** where two sources disagree by more than 10 points on a day (usually a
  spin-off one of them did not adjust for), a third source decides. 17 days were changed, 6 by
  that majority and 11 by hand, and 8 large moves after 2018 were checked by hand and kept.
  Every hand decision is listed with its reason in `data.py`.

**Industries.** The daily returns of 49 groups of US companies since July 1926 come from the free
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
like the cash rate, the known styles and the long history of momentum.

**Company reports.** Profit, revenue, assets and debt come from the reports that companies file with the
SEC, through its free
[data service](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). A figure
counts only from the day it was filed. Companies file the same thing under different names, so
`financials.py` picks each figure by fixed rules, set before any model saw a number. Of 40 random yearly
reports held beside the printed ones, 37 have all four figures right, counting three judgment calls that
are marked in [the list](reference/sec_check.csv). In both runs, each of the five inputs was known for
about 98% of the stocks or more. The days on which the companies announced their results come from the
same service (`report_dates.py`).

## The method

- **Inputs:** ten measures from price and volume, ranked among each day's members: returns
  over 12, 6 and 3 months (skipping the last month), last month's return, volatility, beta
  against SPY, the largest one-day gain, distance from the yearly high, trading value, and
  recent against usual volume. The danger model adds the stock's swing in each of the last 12
  months, and experiments 12 and 13 add five figures from company reports. The industry file has no
  volume, so there the two volume inputs are blank.
- **What is predicted:** each stock's return over the next month, ranked the same way. For danger,
  it is the swing over the next month: the square root of the average squared daily return, as a
  yearly rate.
- **Walk-forward:** each December the model is retrained on every month whose result was
  already known. A month's result counts only from the close after the next decision, so no
  model ever sees a result it would not have had. Tests check that later prices change no
  earlier prediction, that shuffled results score near zero, and that a planted answer is found.
- **Models:** ridge (a penalty of 1.0) and LightGBM (six combinations of leaves and leaf
  sizes, chosen each year on the last 24 months of training data only, five seeds averaged).
  Every setting was fixed before any test-year result, and is the same for stocks and industries.
- **Backtest:** the top 50 stocks, or the top 10 industries, equally weighted, decided at a month-end
  close and traded at the next day's close. Weights drift between month-ends and costs are paid on the
  real trades. A company bought out becomes cash at its last price in the index, and a bankruptcy whose
  prices stop loses 100%.
- **Ranges:** 10,000 resamples, 5th to 95th percentile. Strategies are compared on 21-day blocks of
  daily returns, the same days for both, and scores on blocks of 6 months.
- **Cash:** the Sharpe ratio uses daily returns minus the Treasury bill rate in Kenneth French's
  daily factors. The saved tables of experiments 1 to 5 and the final check do not subtract it.
  The tables above do: they are the same runs, rebuilt exactly, from `results/replay/`.
- **Experiments tried:** fourteen runs in total, all in `results/runs.csv` and `log.md`. They cover
  five strategy versions on stocks (momentum on the 40 stocks, the same with a trend filter,
  momentum on the index members, ridge and LightGBM), the final check, two runs of the danger
  rankings (2013-2023, then once on 2024-2026), which are not a strategy, two runs of ridge and
  LightGBM on industry groups (1950-1999, then once on 2000-2026), momentum over 12 months on the
  industry groups (1950-1999), two runs of ridge and LightGBM on stocks without and with company
  financials (2016-2023, then once on 2024-2026), and the exploratory test of the quarterly reports
  (danger again, on the same months as before). The demo repeats part of experiment 9, so it is not a
  new one.

## Reproduce it

`demo.py`, `industries.py` and `charts.py` need no keys. The S&P 500 runs need free API keys from
[Tiingo](https://www.tiingo.com) and [Nasdaq Data Link](https://data.nasdaq.com), in a `.env` file
next to `demo.py`:

    TIINGO_API_KEY=...
    NASDAQ_DATA_LINK_API_KEY=...
    SEC_CONTACT=Your Name you@example.com

The last line is only for `sec.py` and `report_dates.py`: the SEC asks programs to say who they are, and
nobody else gets it.
Install as for the demo. Then, in order:

```powershell
python -m mvm.sources.data        # member prices into data/prices/; resumes, waits out Tiingo's limits (hours)
python -m mvm.sources.coverage    # missing member-days by year, the chart and the checks above
python -m mvm.engine.baseline --rsp-check                     # equal weight against the RSP fund
python -m mvm.engine.baseline --save sp500_members            # experiment 3: momentum, equal weight, SPY, RSP
python -m mvm.engine.walkforward --model ridge --save ridge   # experiment 4
python -m mvm.engine.walkforward --model lightgbm --save lightgbm   # experiment 5
python -m mvm.experiments.final_check --rehearsal             # the final check's code on 2022-2023
python -m mvm.experiments.final_check                         # once; refuses if results/final_check/ exists
python -m mvm.experiments.replay                              # keeps the daily results of those four runs
python -m mvm.experiments.danger                              # experiment 7: which stocks will swing the most next month
python -m mvm.experiments.danger --rehearsal                  # the danger final run's code on 2022-2023
python -m mvm.experiments.danger --final                      # once; refuses if results/danger_final/ exists
python -m mvm.experiments.explain                             # why the models fell behind: hidden bets, luck, ridge's habits
python -m mvm.experiments.industries                          # experiment 9: the same models on industry groups, 1950-1999
python -m mvm.experiments.industries --momentum-12            # experiment 11: momentum over 12 months against experiment 9
python -m mvm.experiments.industries --rehearsal              # the industry final run's code on 1998-1999
python -m mvm.experiments.industries --final                  # once; refuses if results/industries_final/ exists
python -m mvm.sources.sec                                     # company reports from the SEC (180 MB); resumes
python -m mvm.sources.financials                              # five inputs from those reports, and how complete they are
python -m mvm.experiments.with_financials                     # experiment 12: both models with those five inputs and without
python -m mvm.experiments.with_financials --rehearsal         # the financials final run's code on 2022-2023
python -m mvm.experiments.with_financials --final             # once; refuses if results/with_financials_final/ exists
python -m mvm.sources.report_dates                            # the days of the quarterly reports, from the SEC (55 MB); resumes
python -m mvm.experiments.report_days                         # experiment 14, once; refuses if results/exp_014_report_days/ exists
python -m mvm.charts                                          # draws the pictures in docs/ from the saved results
```

Each saved run writes `results/exp_NNN_<name>/`: the printed report, the statistics, the
ranges, the daily returns or a chart of them (for strategies) and a snapshot of every setting, with the
git commit and a fingerprint of the data files. Free sources revise their prices from time to time, so a new
download may differ slightly from ours; compare its fingerprint with the one in each snapshot. The
price files themselves are not in this repo, because Tiingo's free data may not be shared. `replay.py`
and `explain.py` run only on our price files. The first rebuilds those four runs, checks that every line
of their saved tables comes out the same, and then keeps their daily results in `results/replay/`. The
second starts from those daily results, so it needs no training. `report_days.py` needs our price files too:
it stops if danger's saved scores do not come out the same. `industries.py` downloads its files once
and never refreshes them. They grow every month, so its fingerprint will differ from ours too.

`python -m mvm.engine.walkforward` with no options checks that momentum run through the walk-forward
code gives exactly the backtest's returns. `python -m mvm.experiments.explore` plots the 40-stock data.

## Tests

    pip install -r requirements-dev.txt
    pytest

The tests run on made-up prices and company reports, with no download. They cover the signals, the execution
delay, costs, drifting weights, companies that leave, the ranges, the inputs, the walk-forward
gap and leak tests, both models, the report, the one-run rule of the final runs, the replay, the
danger rankings, the days of the quarterly reports, the hidden bets, the random pickers, the industry
groups with their lock, the SEC downloads, the company figures and the models that see them, the demo
and the pictures.
GitHub Actions runs them on every push.

## Files
- `demo.py`         the demo: ridge on 49 industry groups, 1950 to 1999, in about a minute, with no keys

The rest of the code is in `mvm/`:
- `config.py`       all settings (universe, parameters, costs, the holdout start)
- `charts.py`       draws the pictures from the saved results, all in one style (no prices needed)

`mvm/sources/`, where the numbers come from:
- `data.py`         member prices by company (Yahoo, Tiingo, WIKI), the hand decisions, the 40-stock prices
- `universe.py`     who was in the S&P 500 on each date, with one id per company across renames
- `coverage.py`     how many member-days have no price, by year, and the data checks
- `sec.py`          downloads company reports from the SEC and finds who files them for each company
- `financials.py`   five inputs from those reports (profit, its change, growth in revenue and assets, debt),
                    each known only from the day it was filed
- `report_dates.py` the days on which the companies announced their quarterly results, from the SEC's lists
                    of filings, and whether a stock's next report is due in the coming month

`mvm/engine/`, the backtest, the models and their reports:
- `baseline.py`     monthly top-N momentum and the backtest (drift, costs, companies that leave)
- `features.py`     the model's ten inputs, ranked each day
- `model.py`        the models that rank stocks: ridge (a weighted sum of the inputs) and LightGBM (many small
                    decision trees)
- `walkforward.py`  retrain each December on earlier months only; runs a model with its
                    report (`--model`), or checks that momentum through it matches the backtest
- `inference.py`    90% ranges for differences between strategies and for monthly averages (block bootstrap)
- `report.py`       a model's report: rank correlation, fifths, costs, without the best stock, 90% ranges, verdict
- `experiment.py`   experiment tracking and snapshot saving

`mvm/experiments/`, one file for each question:
- `explore.py`      distribution, volatility, autocorrelation (40 stocks)
- `final_check.py`  every strategy once on January 2024 onwards (`--rehearsal` first); it
                    refuses a second run. Only it, its replay, `explain.py`, `danger.py --final`,
                    `industries.py --final`, `with_financials.py --final`, `report_days.py` and, for the
                    simple rules on the industry groups, `paper_numbers.py` read data from 2024 on
- `replay.py`       rebuilds experiments 3 to 5 and the final check exactly, to keep their daily
                    results, picks and scores, and the same tables with cash subtracted
- `danger.py`       which stocks will swing the most next month: ridge and LightGBM against two simple
                    guesses, through the same walk-forward test, and once on January 2024 to November
                    2026 (`--final`)
- `report_days.py`  exploratory, on years already used, run once: danger's three-month pattern without the
                    days of the quarterly reports, and the standard formula (HAR) told when a report is due
- `explain.py`      why the two return models fell behind, from their saved results: their bets on known
                    styles, 1,000 random pickers to compare with, and what ridge learned each year
- `industries.py`   the same two models on 49 industry groups instead of stocks, 1950 to 1999, and once on
                    January 2000 to October 2026 (`--final`), years that only `paper_numbers.py` opens
                    again, for the simple rules; `--momentum-12` holds momentum over 12 months against them
                    in 1950 to 1999
- `with_financials.py`  ridge and LightGBM on S&P 500 stocks with those five inputs, against the same models
                    without them, 2016 to 2023, and once on January 2024 to November 2026 (`--final`)
- `paper_numbers.py`  the paper's numbers that no other file shows, with 90% and 95% ranges, from the saved
                    results: average scores, how far the industries' scores fell, returns before costs, Sharpe
                    ratios minus equal weight's, and ridge's score on its own training months, the only part
                    that needs the price files. The simple rules on the industry groups are worked out again,
                    with momentum over 12 months since 2000 (added later). All the numbers are in
                    `results/paper_numbers.csv`

Everything else:
- `log.md`          every idea tried, its result and whether it was kept
- `results/`        saved runs, `runs.csv`, the final check, the final runs for danger, industries and company
                    financials, the replay's daily results and the three answers of `explain.py`
- `docs/`           the coverage chart and the pictures from `charts.py`: the four staircases at the top
                    of this page, what $10,000 became with each strategy, how much the stocks in each
                    danger group swung, the three-month pattern, the models' hidden bets, the 1,000 random
                    pickers, what ridge learned, what the industries it liked least and most earned from
                    1950 to 1999, ridge beside 12-month momentum, how well it ranked industries in each
                    decade, what momentum has paid since 1927, and ridge without and with company financials in
                    both periods
- `paper/`          the paper, in progress
- `reference/`      membership files from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT), `symbols.csv`,
                    `sec_registrants.csv` (who files each company's reports with the SEC) and `sec_check.csv`
                    (40 random yearly reports beside the printed ones: 37 have all four figures right)

## Known limitations
- This is research, not advice on what to buy or sell.
- 49 of 890 member companies have no free price data, mostly ones that left in 2008-2010
  (8.0% of member-days missing in 2008, under 1% from 2013).
- Prices are merged from free sources by fixed rules; 17 days were changed and 8 more checked by hand.
- One flat cost per side for every stock and day (20 bps; 10 and 40 also reported), trades at
  the close, no market impact, no taxes.
- No input says how cheap a stock is (its price against its profit or its book value), and nothing
  adjusts for industry or size.
- Company financials were tried only on years that had been used before, for the same models without
  them, and a gain in Sharpe below about 0.15 (2016 to 2023) or 0.2 (2024 to 2026) could have gone unseen.
- One portfolio design: monthly, equal weight, the top 50 stocks or the top 10 industries.
- Eleven test years can only detect a fairly large improvement: about 0.25 of Sharpe over equal
  weight and 0.5 over momentum.
- The first two experiments saw 2024-2026 for momentum and equal weight on the 40 stocks, so
  the final check is unseen for the models but not for those two ideas.
- The danger ranking says which stocks will swing, not which way, and it is not a strategy: nothing
  here shows that it would make or save money.
- The final runs for danger and for company financials are on years that were used once before, for the
  return models.
- On industry groups, 1950-1999, both models beat equal weight and momentum after 20 bps per side
  (experiment 9). That shows the method works, not that anyone could have got rich: trading cost far
  more back then, and nobody could easily buy a whole industry. Quick checks had already looked at
  those years, and momentum over 12 months kept up with both models (experiment 11). In the real test,
  run once on January 2000 to October 2026, neither model beat equal weight or momentum (experiment 10).
- SPY is a research benchmark only. EU retail trades a UCITS equivalent
  (see TRADING_MAP in config.py).

## Not done
- Live paper trading and a nightly signal were in the original README and were not built.
- Inputs that say how cheap a stock is, such as its price against its profit. They need the number of
  shares on each day, adjusted for splits.
- Any new idea would be a new numbered experiment, and there are no unseen years left to test it on
  until more data arrives.
