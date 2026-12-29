"""Supplementary normality check using the repository's saved CSV."""
from pathlib import Path
import pandas as pd
from scipy.stats import shapiro, probplot
import matplotlib.pyplot as plt

path = Path(__file__).resolve().parent
df = pd.read_csv(path / "data" / "stock_comparison_df.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, (symbol, group) in zip(axes, df.groupby("symbol", sort=True)):
    returns = group["Daily_Return (%)"].dropna()
    w, p = shapiro(returns)
    print(f"{symbol}: n={len(returns)}, W={w:.6f}, p={p:.6f}")
    (theoretical, observed), (slope, intercept, _) = probplot(returns, dist="norm")
    ax.scatter(theoretical, observed, color="#285b80", s=28)
    ax.plot(theoretical, intercept + slope * theoretical, color="#b17b38", linewidth=1.6)
    ax.set_title(f"{symbol}  |  W={w:.3f}, p={p:.4f}")
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Daily return (%)")
    ax.grid(alpha=.18)
fig.suptitle("Normal Q–Q plots of saved daily stock returns", fontweight="bold")
fig.tight_layout()
fig.savefig(path / "return-normality-qq.png", dpi=160, bbox_inches="tight")

# Fully annotated correlation heatmap, calculated from the saved CSV.
cols = ["Close", "Volume", "Open", "High", "Low"]
corr = df.loc[df["symbol"] == "AAPL", cols].corr()
fig, ax = plt.subplots(figsize=(6.5, 5.4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols)
ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        value = corr.iloc[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > .65 else "#172c27")
ax.set_title("Apple price and volume correlations\nSaved CSV, March 19–April 17, 2025")
fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
fig.tight_layout()
fig.savefig(path / "apple-correlation-annotated.png", dpi=160, bbox_inches="tight")
print(corr.round(2))
