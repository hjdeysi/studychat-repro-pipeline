"""Stage 6 - REPORT: summary table, arithmetic check and per-seed chart.

Run:  python -m src.report
Reads reports/results_by_seed.csv and reports/results_summary.csv; writes
reports/seed_distribution.png. The arithmetic check recomputes mean, SD, min and max
from the per-seed file and confirms they match the published summary.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

LABELS = {"majority_baseline": "Majority baseline", "tfidf_complementnb": "TF-IDF + ComplementNB",
          "tfidf_logreg": "TF-IDF + LogReg (selected)"}
COLORS = {"majority_baseline": "#9aa0a6", "tfidf_complementnb": "#c77c2e", "tfidf_logreg": "#2a6f97"}


def summary_table(metric: str = "test_f1_macro") -> pd.DataFrame:
    s = pd.read_csv(config.REPORTS_DIR / "results_summary.csv")
    cols = ["model", "n_seeds"] + [f"{metric}_{k}" for k in ("mean", "std", "min", "max")]
    t = s[cols].copy()
    t.columns = ["Model", "n", "Mean", "Sample SD", "Minimum", "Maximum"]
    t["Model"] = t["Model"].map(LABELS)
    return t


def arithmetic_check(metric: str = "test_f1_macro") -> pd.DataFrame:
    by = pd.read_csv(config.REPORTS_DIR / "results_by_seed.csv")
    s = pd.read_csv(config.REPORTS_DIR / "results_summary.csv").set_index("model")
    rows = []
    for model, g in by.groupby("model", sort=False):
        recomputed = {"mean": g[metric].mean(), "std": g[metric].std(ddof=1),
                      "min": g[metric].min(), "max": g[metric].max()}
        diff = max(abs(round(v, 4) - s.loc[model, f"{metric}_{k}"]) for k, v in recomputed.items())
        rows.append({"Model": LABELS[model], "Check": "matches summary (4 decimals)" if diff == 0
                     else "MISMATCH", "Max abs. difference": diff})
    return pd.DataFrame(rows)


def plot(metric: str = "test_f1_macro") -> None:
    by = pd.read_csv(config.REPORTS_DIR / "results_by_seed.csv")
    seeds = [str(s) for s in config.SEEDS]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for model, g in by.groupby("model", sort=False):
        g = g.set_index(g.seed.astype(str)).loc[seeds]
        ax.plot(seeds, g[metric], "o", color=COLORS[model], label=LABELS[model], markersize=7)
        ax.axhline(g[metric].mean(), color=COLORS[model], linestyle="--", linewidth=1)
        for x, y in zip(seeds, g[metric]):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color=COLORS[model])
    ax.set_xlabel("Seed (category, not a numeric scale)")
    ax.set_ylabel("Test macro-F1 (Spring 2025 cohort)")
    ax.set_title("Test macro-F1 per seed · dashed line = mean across 5 seeds")
    ax.set_ylim(0.35, 0.85)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="center right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "seed_distribution.png", metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    print(summary_table().to_string(index=False))
    print()
    print(arithmetic_check().to_string(index=False))
    plot()
    print(f"\nSaved {config.REPORTS_DIR / 'seed_distribution.png'}")


if __name__ == "__main__":
    main()
