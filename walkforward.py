"""Walk-forward ridge prediction of next-day SPY returns, tested against a
block-permutation null.

Timestamp contract:
    label           fwd_ret[t] = close[t+1] / close[t] - 1
    decision point  the close of day t
    consequence     features at row t may use closes up to and including close[t]

Usage:
    python data.py          # download and cache SPY.csv (once)
    python walkforward.py   # yearly IC table, coefficients, permutation test
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATURES = ["mom_20", "vol_20", "ma_ratio"]
TEST_YEARS = range(2020, 2025)
LAM = 1.0          # fixed before any result was seen; not tuned
BLOCK_LEN = 20     # trading days per permutation block
N_PERM = 200
SEED = 0


def build_dataset(path="SPY.csv"):
    """Label and the three features. Drops rolling warm-up rows and the last row (no label)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    close = df["Close"]
    ret = close.pct_change()

    df["fwd_ret"] = ret.shift(-1)                          # close[t] -> close[t+1]
    df["mom_20"] = close.pct_change(20)                    # 20-day momentum
    df["vol_20"] = ret.rolling(20).std()                   # 20-day realised volatility
    df["ma_ratio"] = close / close.rolling(20).mean()      # price vs 20-day average
    return df.dropna()


def ridge_fit(X, y, lam):
    """Closed-form ridge, beta = (X'X + lam*I)^-1 X'y, via solve rather than inv."""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def walk_forward(X, y, dates, lam=LAM, test_years=TEST_YEARS):
    """Expanding window: train on all years before the test year, test on that year.

    With a 1-day label, the last training label is realised at close[first test day],
    which is already known at the first test decision point, so no purge is needed
    (an h-day label would need h - 1 rows purged at each boundary).
    """
    results = []
    for year in test_years:
        train, test = dates.year < year, dates.year == year
        mu, sd = X[train].mean(axis=0), X[train].std(axis=0)   # train-only standardisation
        beta = ridge_fit((X[train] - mu) / sd, y[train], lam)
        pred = ((X[test] - mu) / sd) @ beta
        results.append({
            "year": year,
            "n": int(test.sum()),
            "ic": np.corrcoef(pred, y[test])[0, 1],
            "rank_ic": spearmanr(pred, y[test])[0],
            "beta": beta,
        })
    return results


def mean_ic(X, y, dates, lam=LAM):
    return np.mean([r["ic"] for r in walk_forward(X, y, dates, lam)])


def block_permute(y, block_len, rng):
    """Shuffle contiguous blocks of y (without replacement), keeping order within each block."""
    n = len(y)
    starts = np.arange(0, n, block_len)
    rng.shuffle(starts)
    idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in starts])
    return y[idx]


def permutation_null(X, y, dates, n_perm=N_PERM, block_len=BLOCK_LEN, seed=SEED):
    """Mean walk-forward IC with the label vector block-permuted; everything else unchanged."""
    rng = np.random.default_rng(seed)
    return np.array([mean_ic(X, block_permute(y, block_len, rng), dates) for _ in range(n_perm)])


def plot_null(null, observed, path="null_distribution.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(null, bins=25, color="#257de0", edgecolor="white", linewidth=1.5)
    ax.axvline(observed, color="#191919", linewidth=2)
    ax.annotate(f"observed {observed:.3f}", xy=(observed, ax.get_ylim()[1] * 0.92),
                xytext=(-6, 0), textcoords="offset points", ha="right", color="#191919")
    ax.set_xlabel("mean out-of-sample IC, 2020–2024")
    ax.set_ylabel("permutations")
    ax.set_title(f"Block-permutation null ({len(null)} draws, {BLOCK_LEN}-day blocks)",
                 loc="left", color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#666666")
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def main():
    df = build_dataset()
    X, y, dates = df[FEATURES].to_numpy(), df["fwd_ret"].to_numpy(), df.index

    results = walk_forward(X, y, dates)
    table = pd.DataFrame(results).set_index("year")
    coefs = pd.DataFrame(table.pop("beta").tolist(), index=table.index, columns=FEATURES)

    print("Out-of-sample IC by test year")
    print(table.round(3).to_string())
    print(f"mean IC {table['ic'].mean():.4f} | mean rank IC {table['rank_ic'].mean():.4f}\n")
    print("Ridge coefficients (standardised features)")
    print(coefs.round(4).to_string(), "\n")

    observed = table["ic"].mean()
    null = permutation_null(X, y, dates)
    n_exceed = int((null >= observed).sum())
    p = (n_exceed + 1) / (len(null) + 1)   # add-one: a finite permutation test can't give p = 0
    z = (observed - null.mean()) / null.std()
    print(f"Block-permutation null ({N_PERM} draws, {BLOCK_LEN}-day blocks)")
    print(f"observed {observed:.4f} | null mean {null.mean():.4f} | null sd {null.std():.4f}")
    print(f"z = {z:.1f} | {n_exceed}/{len(null)} null draws >= observed | p = {p:.4f}")

    try:
        plot_null(null, observed)
    except ImportError:
        print("matplotlib not installed; skipping figure")


if __name__ == "__main__":
    main()
