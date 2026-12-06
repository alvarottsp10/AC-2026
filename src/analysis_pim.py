"""Análises adicionais de (c) PIM: significância, perda dos estreantes e veteranos, erros por grupo.

Executar com: python -m src.analysis_pim
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .data import ROOT, load_dev
from .pim import (FEATURES, ROOKIE_FEATURES, build_dataset, dataset_years, final, last_season, random_forest,
                  rookie_model, scores, veteran_model, walk_forward)
from .stats import paired_stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
PERIODS = {"selection": config.SELECTION_YEARS, "holdout": config.HOLDOUT_YEARS}
ROOKIE_LOSSES = ["absolute_error", "squared_error", "poisson", "quantile_0.5"]
ENFORCER_PIM = 200


def pim_data():
    dev = load_dev()
    return build_dataset(dev, dataset_years(dev))


# ---------- 11. Significância de (c) ----------

def significance_rows_pim(data=None):
    data = pim_data() if data is None else data
    all_years = config.SELECTION_YEARS + config.HOLDOUT_YEARS
    seasons = {name: walk_forward(data, all_years, predict) for name, predict in
               [("final", final), ("last_season", last_season)]}
    error = {name: (season["prediction"] - season["PIM"]).abs() for name, season in seasons.items()}
    by_year = {name: error[name].groupby(seasons[name]["year"]).mean() for name in error}
    rows = []
    for period, years in {**PERIODS, "all": all_years}.items():
        first, second = by_year["final"][years], by_year["last_season"][years]
        rows.append({"question": "(c)", "comparison": "final vs last_season (per-season MAE)", "period": period,
                     "metric": "mae", "mean_first": first.mean(), "mean_second": second.mean(),
                     **paired_stats((second - first).to_numpy())})
        # Erros ao nível do jogador: não independentes (mesmo jogador em várias épocas, mesma equipa/época); só indicativo
        mask = seasons["final"]["year"].isin(years)
        diff = (error["last_season"] - error["final"])[mask]
        rows.append({"question": "(c)", "comparison": "final vs last_season (player-level, non-independent)",
                     "period": period, "metric": "mae", "mean_first": error["final"][mask].mean(),
                     "mean_second": error["last_season"][mask].mean(), "n": len(diff), "mean_diff": diff.mean(),
                     "wins": f"{int((diff > 0).sum())}/{len(diff)}", "ties": int((diff == 0).sum()),
                     "wilcoxon_p": wilcoxon(diff[diff != 0]).pvalue,
                     "note": "players are not independent; p-value indicative only"})
    return rows


# ---------- 14. Perda dos estreantes ----------

def rookie_with_loss(loss):
    def predict(train, test):
        rookies = train[train["rookie"] == 1]
        if loss == "quantile_0.5":
            model = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_depth=4, learning_rate=0.05,
                                                  max_iter=300, min_samples_leaf=30, random_state=0)
        else:
            model = HistGradientBoostingRegressor(loss=loss, max_depth=4, learning_rate=0.05, max_iter=300,
                                                  min_samples_leaf=30, random_state=0)
        return model.fit(rookies[ROOKIE_FEATURES], rookies["PIM"]).predict(test[ROOKIE_FEATURES])
    return predict


def rookie_loss_rows(data=None):
    data = pim_data() if data is None else data
    rows = []
    for loss in ROOKIE_LOSSES:
        result = scores(walk_forward(data, config.SELECTION_YEARS, rookie_with_loss(loss)))
        rows.append({"grid": "ROOKIE_LOSS", "value": loss, "chosen": loss == "absolute_error",
                     "mae_rookies": result["mae_rookies"], "rmse": result["rmse"]})
    return rows


# ---------- 16. Perda dos veteranos ----------

def veteran_hgb(loss, **extra):
    def predict(train, test):
        model = HistGradientBoostingRegressor(loss=loss, max_depth=4, learning_rate=0.05, max_iter=300,
                                              min_samples_leaf=30, random_state=0, **extra)
        return model.fit(train[FEATURES], train["PIM"]).predict(test[FEATURES])
    return predict


VETERAN_MODELS = {
    "forest_leaf10_squared_error (previous)": lambda train, test: random_forest(train, test, leaf=10),
    "hgb_absolute_error": veteran_hgb("absolute_error"),
    "hgb_quantile_0.5": veteran_hgb("quantile", quantile=0.5),
    "forest_absolute_error": veteran_model,  # a usada em pim.final
}


def with_rookies(veteran):
    def predict(train, test):
        return np.where(test["rookie"] == 1, rookie_model(train, test), veteran(train, test))
    return predict


def veteran_experiment(data):
    rows = {name: {"period": "selection", **scores(walk_forward(data, config.SELECTION_YEARS, with_rookies(veteran)))}
            for name, veteran in VETERAN_MODELS.items()}
    table = pd.DataFrame(rows).T
    current = "forest_leaf10_squared_error (previous)"
    best = table["mae"].idxmin()
    adopt = best != current and table.loc[best, "mae"] < table.loc[current, "mae"]
    table["adopt"] = [adopt and name == best for name in table.index]  # melhora face à regra anterior (só seleção)
    # Holdout uma só vez, apenas para o candidato com menor MAE de seleção
    holdout = scores(walk_forward(data, config.HOLDOUT_YEARS, with_rookies(VETERAN_MODELS[best])))
    holdout_row = pd.DataFrame({best: {"period": "holdout", **holdout, "adopt": adopt}}).T
    return pd.concat([table, holdout_row]).rename_axis("veteran_model").reset_index()


# ---------- 19. Erros por grupo no holdout ----------

def group_label(season):
    first = season["pos"].str[0].replace({"W": "F"}).fillna("unknown")
    return first


def group_errors(season, groups):
    rows = []
    for kind, labels in groups.items():
        for label, table in season.groupby(labels):
            error = table["prediction"] - table["PIM"]
            baseline = table["baseline"] - table["PIM"]
            rows.append({"grouping": kind, "group": label, "players": len(table), "mae_final": error.abs().mean(),
                         "mae_last_season": baseline.abs().mean(), "bias_final": error.mean(),
                         "mean_pim": table["PIM"].mean()})
    return pd.DataFrame(rows)


def error_analysis(data):
    season = walk_forward(data, config.HOLDOUT_YEARS, final)
    season["baseline"] = walk_forward(data, config.HOLDOUT_YEARS, last_season)["prediction"].to_numpy()
    groups = {
        "position": group_label(season),
        "experience": season["rookie"].map({1: "rookies", 0: "veterans"}),
        "enforcer": (season["pim_1"] >= ENFORCER_PIM).map({True: f"enforcers (last-season PIM >= {ENFORCER_PIM})",
                                                           False: "others"}),
    }
    return group_errors(season, groups)


def error_figure(table):
    FIGURES.mkdir(parents=True, exist_ok=True)
    titles = {"position": "By position", "experience": "Rookies vs veterans", "enforcer": "Enforcers"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (kind, title) in zip(axes, titles.items()):
        part = table[table["grouping"] == kind].set_index("group")[["mae_final", "mae_last_season"]]
        part.columns = ["final model", "last season (baseline)"]
        part.plot.bar(ax=ax, title=title, rot=20, legend=ax is axes[0])
        ax.set(xlabel="")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", fontsize=7)
    axes[0].set_ylabel("MAE of PIM (holdout)")
    plt.tight_layout()
    plt.savefig(FIGURES / "c_erro_por_grupo_holdout.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    data = pim_data()
    OUTPUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    experiment = veteran_experiment(data)
    experiment.to_csv(OUTPUT / "validation_pim_loss_experiment.csv", index=False)
    print(f"\n(c) Perda dos veteranos (anos de seleção; holdout só para o melhor)\n{experiment.round(3).to_string(index=False)}")

    errors = error_analysis(data)
    errors.to_csv(OUTPUT / "validation_pim_error_analysis.csv", index=False)
    error_figure(errors)
    print(f"\n(c) Erro no holdout por grupo\n{errors.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
