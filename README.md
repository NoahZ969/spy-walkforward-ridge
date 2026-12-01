# Daily SPY Return Prediction — Walk-Forward Ridge

A small end-to-end research pipeline: predict next-day SPY returns from three
price-derived features, validated walk-forward, with the null distribution
calibrated empirically rather than assumed.

The point of the exercise was methodology, not alpha discovery. The effect it
finds is well documented; what matters is that the machinery around it is
correct and that the significance claim is honest.

**Result:** mean out-of-sample IC 0.088 over 2020–2024, 3.2 null standard
deviations above a block-permutation null (0/200 permutations reached it).

![Block-permutation null distribution of mean IC, with the observed value](null_distribution.png)

## Quick start

```bash
pip install -r requirements.txt
python data.py          # download and cache SPY.csv
python walkforward.py   # IC table, coefficients, permutation test, figure (~2 s)
```

---

## Data

Daily SPY OHLCV from Yahoo Finance, 2015-01-01 to 2025-01-01, auto-adjusted for
splits and dividends. Cached to `SPY.csv` after first download (not committed;
`data.py` regenerates it). Only `Close` is used. Because the closes are
dividend-adjusted, returns are approximately total returns.

Newer versions of `yfinance` return a MultiIndex column header; the ticker level
is dropped before saving so the CSV round-trips cleanly with
`pd.read_csv("SPY.csv", index_col=0, parse_dates=True)`.

---

## Timestamp contract

Stated before any feature was written, because every leakage bug traces back to
an unstated assumption here.

```
Label:          fwd_ret[t] = return from close[t] to close[t+1]
Decision point: the close of day t
Consequence:    every feature at row t may use data up to and including close[t]
```

Under this contract the features below need no `.shift()` — they are computed
from closes through day t, and the label begins at close[t]. Had the decision
point been the *open* of day t, close[t] would be unavailable and every feature
would need shifting by one.

The rule is that the decision point determines the shift, not convention.

---

## Features

| Feature | Definition | Rationale |
|---|---|---|
| `mom_20` | `Close.pct_change(20)` | 20-day momentum |
| `vol_20` | `Close.pct_change().rolling(20).std()` | 20-day realized volatility |
| `ma_ratio` | `Close / Close.rolling(20).mean()` | Price relative to its 20-day average |

All three are **ratios or returns, never levels**. A raw moving average in
dollars (~170 in 2015, ~600 in 2024) is non-stationary: a single fitted
coefficient cannot mean the same thing across the sample, and the regression
would latch onto the price trend. This is the spurious-regression problem
applied to feature construction.

Rows lost to warm-up (rolling windows) and to the forward shift are dropped.

---

## Model and validation

**Ridge regression**, solved directly from the normal equations:

```
β̂ = (X'X + λI)⁻¹ X'y
```

implemented as `np.linalg.solve(X.T @ X + lam*np.eye(p), X.T @ y)`.
`solve` rather than `inv`: it factors once and back-substitutes, which is
cheaper and numerically more stable than forming the inverse. (X'X + λI is
symmetric positive definite, so a Cholesky solver would also work; at p = 3 the
difference is immaterial.) No intercept is fitted: features are centred with
the training mean, which leaves the slopes unchanged, and IC ignores constant
offsets.

λ = 1.0, fixed. Chosen before any results were seen; not tuned.

**Walk-forward split.** Train on all data before the test year, test on that
year, for test years 2020–2024. Expanding window. Random k-fold would place
future observations in the training set — with serially correlated features and
forward-looking labels, that leaks.

No purge is needed at the boundary. The last training label (close[T] to
close[T+1]) is realised at close[T+1], which is already known at the first test
decision point. In general an h-day label needs h − 1 rows purged. No embargo is
needed either, because the window only expands forward and never trains on data
after a test year.

**Standardization fitted on train only.** Mean and standard deviation come from
the training window and are applied unchanged to the test window. Computing
them over the full sample would let test-period information into the training
transform. Ridge needs standardization at all because its penalty λ‖β‖² treats
every coefficient equally, so features on different scales are penalized
unequally — ridge is not scale-invariant.

**Metrics.** Information coefficient (Pearson correlation between prediction
and realized return) and rank IC (Spearman), computed per test year and then
averaged across the five years.

---

## Results

| Test year | IC | Rank IC | N |
|---|---|---|---|
| 2020 | 0.041 | 0.059 | 253 |
| 2021 | 0.177 | 0.144 | 252 |
| 2022 | 0.080 | 0.066 | 251 |
| 2023 | 0.043 | 0.036 | 250 |
| 2024 | 0.099 | 0.142 | 251 |
| **Mean** | **0.088** | **0.090** | |

### Check 1 — rank IC

Pearson and Spearman agree closely (0.088 vs 0.090), and no year collapses
under the rank transform. The correlation is therefore not driven by a handful
of extreme days — a real risk with fat-tailed returns, where a few observations
can dominate a Pearson correlation.

2020 is the sharpest test, containing the COVID crash and several ±10% days.
Its Pearson IC is *lower* than its rank IC, so the extremes were working
against the signal rather than creating it.

### Check 2 — coefficient stability

| Year | `mom_20` | `vol_20` | `ma_ratio` |
|---|---|---|---|
| 2020 | +0.0004 | +0.0002 | −0.0008 |
| 2021 | +0.0001 | +0.0004 | −0.0005 |
| 2022 | +0.0001 | +0.0004 | −0.0005 |
| 2023 | +0.0004 | +0.0003 | −0.0008 |
| 2024 | +0.0004 | +0.0003 | −0.0007 |

No sign flips, and magnitudes are stable to within a factor of two. The model
finds the same relationship in each window rather than a different one per year.

`ma_ratio` negative is **short-horizon mean reversion**: price above its 20-day
average predicts a lower next-day return. `mom_20` positive is mild
longer-horizon momentum pulling the other way. Both are consistent with the
standard picture of reversion at daily horizons and momentum at multi-month
horizons.

Scale check: coefficients around 5e-4 on standardized features mean a
one-standard-deviation move shifts the prediction by roughly 5 basis points —
the right order of magnitude for a daily signal, and consistent with IC ≈ 0.09.

### Check 3 — block permutation test

The decisive check, and the one neither metric above can perform: **could this
pipeline produce IC = 0.088 with no feature–label relationship present at all?**

Method: block-permute the entire label vector (contiguous blocks of 20 days,
shuffled without replacement), leaving the feature matrix, split boundaries,
standardization and λ untouched. Re-run the identical walk-forward loop. Repeat
200 times.

Blocks rather than a plain shuffle: a plain permutation destroys volatility
clustering and serial correlation, producing a null series that does not
resemble real returns. Block permutation preserves local dependence while
breaking alignment with the features — a stricter and more realistic null.

```
Observed mean IC : 0.0880
Null mean        : -0.0018
Null sd          : 0.0277
Observed         : 3.2 sd above null
p                : (0 + 1) / (200 + 1) ≈ 0.005  (0/200 permutations reached the observation)
```

With 200 permutations the smallest attainable p-value is 1/201, so the
honest statement is p ≈ 0.005, not p = 0. More permutations would tighten
the bound.

The null centres on zero, so the pipeline does not manufacture IC from noise —
no lookahead, no structural artifact in the split, no bug in the scaling.

The null sd of 0.0277 is the more useful number: it is the noise floor for a
five-year mean IC at this sample size. Any observed IC must be read against it.

---

## What can and cannot be claimed

**Supported.** The relationship is not a pipeline artifact and is distinguishable
from noise at this sample size. It is stable in sign and magnitude across five
out-of-sample years, survives a rank-based robustness check, and has a coherent
economic interpretation.

**Not supported — tradeability.** An IC of 0.09 on a daily-rebalanced signal
implies turning the position over every day. Against a daily return standard
deviation near 1%, a few basis points of spread and slippage per round trip
consume a substantial fraction of the edge. "Is the IC real" and "is the
strategy tradeable" are separate questions; only the first is addressed here.

**Not supported — novelty.** Short-horizon reversion in index ETFs is well
documented. Recovering a known effect with correct methodology was the goal.

**Validity condition.** λ and the feature set were fixed before any result was
seen, so no selection bias enters the permutation test. Iterating on features
until the IC improves would invalidate it — the null would then need to account
for the search, which is the nested-cross-validation problem in another form.

---

## Next steps

Two extensions worth doing, both of which sharpen the existing result rather
than chasing a larger one.

### 1. Bootstrap a confidence interval on the IC

The permutation test establishes that 0.088 is distinguishable from zero. It
does not say how precisely 0.088 is estimated. A block bootstrap over the
pooled out-of-sample predictions would give an interval rather than only a
p-value.

Method: pool the five years of `(pred, realised)` pairs, resample contiguous
blocks of ~20 days with replacement, recompute the IC on each resample, take
the 2.5th and 97.5th percentiles of the resulting distribution.

Blocks rather than i.i.d. resampling for the same reason as the permutation
test: daily returns have volatility clustering, and resampling individual days
destroys the dependence that drives the estimator's true variability — which
understates the standard error, often badly.

Expected outcome: an interval roughly 0.088 ± 0.05, consistent with the null sd
of 0.0277 already measured. Worth having as a stated error bar rather than an
inference.

### 2. Tune λ by inner cross-validation

λ is currently fixed at 1.0. The honest version selects it from data.

Method: within each training window, run an inner k-fold (or inner
walk-forward) CV over a log-spaced grid of λ, pick the minimiser, refit on the
full training window with that λ, then predict the test year as before. The
outer walk-forward loop stays as the performance estimate — this is nested
cross-validation, with the inner loop tuning and the outer loop scoring on data
the tuning never saw.

Note the trap this avoids: reporting the inner CV score as the performance
estimate would be optimistically biased, since λ was chosen to minimise exactly
that score.

Expected outcome: the IC barely moves. With three features and ~1,200 training
observations, the problem is nowhere near the regime where regularisation
matters — X'X is well conditioned and λ = 1.0 is already close to no
regularisation at all. That is itself the finding worth recording: knowing when
a technique is irrelevant is as useful as knowing how to apply it.

If the IC *does* move materially, that would indicate the features are more
collinear than expected, which is worth investigating via the singular values
of the standardised X.

### Explicitly not a next step

**Adding features.** Every additional feature is another hypothesis test, and
there is no multiple-testing correction in place here. Iterating on features
until the IC improves would invalidate the permutation test and is the standard
route to an overfitted backtest.

The honest way to extend the research is a cross-sectional universe of stocks
with cross-sectional IC, not more features on a single ticker — a substantially
larger project, and one that would need its own validity design from the start.

---

## Files

```
data.py                 download and cache SPY OHLCV (writes SPY.csv, git-ignored)
walkforward.py          label, features, walk-forward loop, three checks, figure
null_distribution.png   permutation null vs observed mean IC
requirements.txt        dependencies
```

---

## Methodological note

The permutation test is borrowed directly from gravitational-wave search
methodology. Detector noise is non-Gaussian and non-stationary, so the analytic
null distribution of the matched-filter statistic does not hold in the tail
where the detection threshold sits. The response is to measure the background
empirically with **time slides** — shifting detectors past one another so no
real coincident signal can survive, then running the identical pipeline on the
result.

Block-permuting the labels here is the same construction: destroy the structure
a real relationship would have, preserve everything else about the noise, and
run the pipeline end to end. On fat-tailed, autocorrelated financial data the
motivation is identical — the textbook null for a t-statistic is not
trustworthy, so calibrate it against the data instead.