"""
Rolling-origin benchmark: validation years 2007-2009 pick the models, test years 2010-2012 check them.
Writes docs/results.md and figures to docs/.
"""

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsforecast.data import load, split_at  # noqa: E402
from tsforecast.evaluate import add_combination, forecasts_for_year, score  # noqa: E402

VAL_YEARS, TEST_YEARS = [2007, 2008, 2009], [2010, 2011, 2012]
CACHE = ROOT / "docs" / ".forecast_cache.pkl"
DOCS = ROOT / "docs"


def main():
    wide, meta = load()
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    for year in VAL_YEARS + TEST_YEARS:
        if year not in cache:
            cache[year] = forecasts_for_year(wide, meta, year)
            CACHE.write_bytes(pickle.dumps(cache))
            print(f"forecasts for {year} done", flush=True)

    val = pd.concat([score(wide, y, cache[y]) for y in VAL_YEARS])
    val_rank = val.groupby("model")["MASE"].mean().sort_values()
    top3 = list(val_rank.index[:3])
    for y in VAL_YEARS + TEST_YEARS:
        add_combination(cache[y], top3, "Combination: top-3 on validation")
    val = pd.concat([score(wide, y, cache[y]) for y in VAL_YEARS])
    test = pd.concat([score(wide, y, cache[y]) for y in TEST_YEARS])

    def kind(m):
        return "global" if m.startswith("Global") else ("combination" if m.startswith("Combination") else "local")

    table = pd.DataFrame({
        "type": [kind(m) for m in val.groupby("model").groups],
        "val MASE": val.groupby("model")["MASE"].mean(),
        "test MASE": test.groupby("model")["MASE"].mean(),
        "test MAE (°C)": test.groupby("model")["MAE"].mean(),
        "test RMSE (°C)": test.groupby("model")["RMSE"].mean(),
    }).sort_values("test MASE")
    table["val rank"] = table["val MASE"].rank().astype(int)
    table["test rank"] = table["test MASE"].rank().astype(int)

    # which model is best per city on test, and how results depend on latitude
    per_city = test.groupby(["city", "model"])["MASE"].mean().unstack()
    wins = per_city.idxmin(axis=1).value_counts()
    band = pd.cut(meta.loc[per_city.index, "lat"].abs(), [0, 23.5, 40, 90], labels=["tropics (<23.5°)", "subtropics (23.5-40°)", "mid/high latitudes (>40°)"])
    best_local = table[table.type == "local"].index[0]
    best_global = table[table.type == "global"].index[0]
    by_band = per_city.groupby(band, observed=True)[[best_local, best_global, "Seasonal naive"]].mean().round(3)
    by_band["cities"] = band.value_counts().astype(int)
    by_band.index.name = "latitude band"

    def fmt(df):
        return df.to_markdown(floatfmt=".3f").replace("43.000", "43").replace("41.000", "41").replace("16.000", "16")
    md = [
        f"Validation years {VAL_YEARS}, test years {TEST_YEARS}; 100 cities; 12-month-ahead forecasts from each January.",
        f"Top-3 on validation (combined by simple average): {', '.join(top3)}.\n",
        "## All models (mean over cities and years)\n", fmt(table),
        "\n## Best model per city on the test years\n", fmt(wins.rename("cities").to_frame()),
        f"\n## Test MASE by latitude band (best local = {best_local}, best global = {best_global})\n", fmt(by_band),
    ]
    (DOCS / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figure 1: test MASE per model
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = {"local": "#4c78a8", "global": "#f58518", "combination": "#54a24b"}
    t = table.sort_values("test MASE", ascending=False)
    ax.barh(t.index, t["test MASE"], color=[colors[k] for k in t.type])
    ax.axvline(1.0, ls="--", c="gray")
    ax.set_xlabel("test MASE (1 = seasonal naive in-sample error)")
    ax.set_title("Monthly temperature, 100 cities, test years 2010-2012")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], loc="upper right")
    ax.set_xlim(0, 1.45)
    for y, v in enumerate(t["test MASE"]):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "mase_by_model.png", dpi=130)

    # figure 2: example forecasts for 2012
    cities = [c for c in ["Berlin", "Sydney", "Singapore", "Chicago"] if c in wide.columns]
    train, actual = split_at(wide, 2012)
    fig, axes = plt.subplots(1, len(cities), figsize=(4 * len(cities), 3.2), sharey=False)
    for ax, city in zip(axes, cities):
        j = list(wide.columns).index(city)
        hist = train[city].iloc[-24:]
        ax.plot(hist.index, hist.values, c="black", lw=1, label="history")
        ax.plot(actual.index, actual[city], c="black", lw=2, label="actual 2012")
        for m, c in ((best_local, "#4c78a8"), (best_global, "#f58518"), ("Combination: top-3 on validation", "#54a24b")):
            ax.plot(actual.index, cache[2012][m][:, j], c=c, lw=1.5, ls="--", label=m)
        ax.set_title(city)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("°C")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "example_forecasts.png", dpi=130)


if __name__ == "__main__":
    main()
