# Experiment log



| # | Date | What changed | Key result (net of costs) | Kept? | Notes |
|---|------|--------------|---------------------------|-------|-------|
| 1 | 2026-10-22 | Baseline: top 10 by 6m-1m momentum, monthly, 20 bps/side, 40 large caps, 2010-2026 | Mom net: CAGR 20.1%, Sharpe 1.03, MaxDD -30.2%. Trend-filter variant: 13.0%, 0.84, -30.4%. SPY: 14.9%, 0.91, -33.7% | Baseline kept; trend filter rejected | Survivorship-biased universe. Turnover 6.8x/yr |
| 2 | 2026-10-22 | Added equal-weight universe benchmark (no strategy change) | EW universe: CAGR 18.1%, Sharpe 1.10, MaxDD -31.5% | Kept as benchmark | Most of the gap vs SPY is the stock list. Momentum Sharpe not better than EW. EW line assumes zero costs |
| 3 | 2026-12-23 | Universe is now each day's S&P 500 members, including companies that left; top 50 by 6m-1m momentum, monthly, 2-day delay, 20 bps/side, 2013-2023 | Mom net: CAGR 11.1%, Sharpe 0.63, MaxDD -34.1%. EW: 12.2%, 0.73, -39.7%. SPY: 13.4%, 0.82, -33.7%. RSP: 12.0%, 0.72, -39.0% | Kept as the bar | Momentum minus EW: Sharpe -0.10 [90%: -0.39, +0.16], yearly return -1.1% [-6.6%, +4.3%]; every range includes zero. Costs take 2.2 points a year (turnover 9.9x/yr). French correlation 0.85. 49 of 890 companies have no prices |
| 4 | 2026-12-23 | Ridge (penalty 1.0, no intercept) on the ten ranked inputs, retrained each December 2012-2022 on earlier months only (walk-forward), top 50, 20 bps/side, 2013-2023 | Ridge (20 bps): CAGR 8.1%, Sharpe 0.46, MaxDD -46.8%. EW: 12.2%, 0.73. Momentum: 11.1%, 0.63 | Rejected (plan's verdict: no evidence that the model helps) | Monthly rank correlation +0.001 (t 0.05), above zero in 47% of months. Fifths, lowest to highest: +15.5%, +12.1%, +10.6%, +11.6%, +11.6%. Ridge minus EW: Sharpe -0.27 [90%: -0.45, -0.12], fully below zero; minus momentum: -0.17 [-0.49, +0.16]. Turnover 14.8x/yr; 11.3% before costs, 4.9% at 40 bps. Without DRI (best stock): 8.0%. Weights kept the 2008-2012 pattern (12m minus 6m, avoid volatility) for years |
| 5 | 2026-12-23 | LightGBM on the ten ranked inputs: six combinations (7/15/31 leaves, 200/1000 rows per leaf) chosen each December on the last 24 months, five seeds averaged, retrained each December 2012-2022 (walk-forward), top 50, 20 bps/side, 2013-2023 | LightGBM (20 bps): CAGR 5.7%, Sharpe 0.37, MaxDD -43.5%. EW: 12.2%, 0.73. Momentum: 11.1%, 0.63 | Rejected (plan's verdict: no evidence that the model helps) | Monthly rank correlation +0.010 (t 0.97), above zero in 50% of months. Fifths, lowest to highest: +12.0%, +13.1%, +12.7%, +13.2%, +10.6% (its favourite fifth did worst). LightGBM minus EW: Sharpe -0.36 [90%: -0.55, -0.20], yearly return -6.5% [-10.0%, -2.9%], both fully below zero; minus momentum: Sharpe -0.26 [-0.59, +0.08]. Turnover 18.1x/yr; 9.6% before costs, 1.9% at 40 bps. Without NVDA (best stock): 5.5%. Chosen settings changed most years (7/200 to 31/1000), a sign the choice was mostly noise |
| 6 | 2026-12-23 | Final check (step 7), run once: every strategy on 2024-01-03 to 2026-11-30, models retrained each December 2023-2025 on earlier months only, nothing changed from experiments 3-5 | Ridge (20 bps): CAGR 8.0%, Sharpe 0.49. LightGBM (20 bps): 8.2%, 0.55. EW: 13.3%, 0.95. Momentum: 15.6%, 0.69. SPY: 17.6%, 1.09 | Final: no model, input or setting changes after this | Ridge minus EW: Sharpe -0.46 [90%: -0.97, -0.03]; LightGBM minus EW: -0.40 [-0.84, -0.01]: both fully below zero, as in 2013-2023 (not once cash is subtracted, see the replay below). Against momentum both include zero (-0.19 and -0.14), as does momentum minus EW (-0.27). Rank correlation +0.003 (ridge) and +0.010 (LightGBM). Consistent with the walk-forward, but not proof |
| - | 2026-12-23 | Replay of experiments 3 to 5 and the final check with the same prices, functions and settings, to keep their daily results and to subtract cash in the Sharpe ratio. Not an experiment, so no number | Every line of the four runs' saved tables came out the same. Sharpe minus cash, 2013-2023: Ridge 0.41, LightGBM 0.32, Momentum 0.57, EW 0.67, SPY 0.76, RSP 0.66. January 2024 to November 2026: Ridge 0.26, LightGBM 0.28, Momentum 0.51, EW 0.63, SPY 0.80, RSP 0.64 | Nothing to keep or reject | Rows 1 to 6 do not subtract cash; every later run does. Final check against EW: Ridge -0.37 [-0.87, +0.06], LightGBM -0.35 [-0.79, +0.04], so both ranges now include zero. 2013-2023 against EW: -0.26 [-0.44, -0.10] and -0.35 [-0.54, -0.20], still fully below zero. The cash rates are rounded to 0.01% a day, which moves a Sharpe by about 0.02 at most. Saved in `results/replay/` |

Strategy versions tried: 5 (momentum top 10, momentum with trend filter, momentum top 50 on the index members, ridge on the ten inputs, LightGBM on the ten inputs)

## Decisions and rejected ideas
 
- **Trend filter (200d SPY average, month-end check): rejected.** Gave up about 7 points of CAGR and did not reduce max drawdown (-30.4% vs -30.2%). The 2020 crash was too fast for a month-end rule and the filter sat in cash through the rebounds. Do not re-tune it on this data. If it is revisited, log each variant as a new configuration and update the counter above.
## Bar the ML model must beat (net of costs, out of sample)
 
From experiment 3, 2013-2023, on each day's S&P 500 members. Later runs subtract cash in the Sharpe, so they are compared with the second Sharpe number:

1. Equal weight (CAGR 12.2%, Sharpe 0.73, minus cash 0.67)
2. Momentum, top 50 (CAGR 11.1%, Sharpe 0.63, minus cash 0.57)
3. Buy & hold SPY (CAGR 13.4%, Sharpe 0.82, minus cash 0.76)

Experiments 1 and 2 used 40 hindsight-picked stocks, so their numbers are kept only as history. The model counts as better only if its Sharpe after costs beats both equal weight and momentum, with both 90% ranges fully above zero.
 
## Looked at before the next experiments

Quick checks outside this repo, made before the next steps were planned, had already looked at danger (how much each stock's price swings) on 2013 to 2023, and at both models on industry groups from 1950 to 1999. That is why the real tests are danger from January 2024 on (step 2b) and industry groups from February 2000 on (step 4b).

## Holdout
 
`HOLDOUT_START = "2024-01-01"` is set in `config.py`. `get_prices()` drops every date from then on unless it is called with `final=True`, which only the final check and its replay may do. Experiments 1 and 2 were run before this lock and saw 2024 to October 2026, so the holdout is unseen for the ML model but not for momentum or equal weight.

The final check ran once on 23 December 2026 from commit `b1f7eb2`, covering 2024-01-03 to 2026-11-30 (results in `results/final_check/`). `final_check.py` refuses to run again. No model, input or setting changes after it; a new idea would be a new numbered experiment, and it could not be tested on unseen years.