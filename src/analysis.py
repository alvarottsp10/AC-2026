"""Análises adicionais de (a) e (b): significância, pesos, ablação do plantel, afinação e erros.

Tudo é escolhido apenas com os anos de seleção; o holdout é só uma verificação posterior.
Executar com: python -m src.analysis
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score

from . import config
from .analysis_pim import rookie_loss_rows, significance_rows_pim
from .data import ROOT, load_dev
from .evaluate import PERIODS, ranking_scores, walk_forward
from .features import TEAM_FEATURES, build_dataset, training_years
from .models import (BLEND_RIDGE, COACH_MODELS, COACH_POLICIES, RIDGE_ALPHA, expected_changes, last_season_points,
                     linear, pick_changes, POINTS_MODELS)
from .ranking import conference_ranking
from .stats import paired_stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
FINAL_A = "final (ridge + last_season)"

# Variáveis que dependem do plantel revelado na pré-época (Scoring/Goalies da época a prever)
ROSTER_MINIMAL = ["new_players", "core_games"]
ROSTER_PLAYERS = ROSTER_MINIMAL + ["top6_points", "top12_points", "core_plus_minus", "core_age", "returning"]
ROSTER_ALL = ROSTER_PLAYERS + ["goalie_save_pct", "goalie_minutes"]

RIDGE_GRID = [1, 3, 10, 30, 100, 300, 1000]
BLEND_GRID = [0, 0.25, 0.5, 0.75, 1]


def with_periods(function):
    """Aplica function(years) à seleção, ao holdout e à união, devolvendo um dicionário por período."""
    return {**{period: function(years) for period, years in PERIODS.items()},
            "all": function(config.SELECTION_YEARS + config.HOLDOUT_YEARS)}


# ---------- 11. Significância ----------

def rank_error_by_season(teams, years, predict):
    season = walk_forward(teams, years, predict)
    return pd.Series({year: ranking_scores(table)["rank_error"] for year, table in season.groupby("year")})


def coach_f1_by_season(teams, years, predict, target="coach_change_any", picks=False):
    scores = {}
    for year in years:
        season = walk_forward(teams, [year], predict)
        if picks:
            chosen = season["prediction"].astype(int)
        else:
            how_many = expected_changes(teams[teams["year"] < year], (teams["year"] == year).sum(), target)
            chosen = pick_changes(season["prediction"], how_many)
        scores[year] = f1_score(season[target], chosen)
    return pd.Series(scores)


def significance_row(question, comparison, period, metric, first, second, lower_is_better):
    # diff > 0 favorece sempre o primeiro modelo
    diff = (second - first) if lower_is_better else (first - second)
    return {"question": question, "comparison": comparison, "period": period, "metric": metric,
            "mean_first": first.mean(), "mean_second": second.mean(), **paired_stats(diff.to_numpy())}


def significance_rows(teams):
    rows = []
    all_years = config.SELECTION_YEARS + config.HOLDOUT_YEARS
    final = rank_error_by_season(teams, all_years, POINTS_MODELS[FINAL_A])
    last = rank_error_by_season(teams, all_years, POINTS_MODELS["last_season"])
    f1 = {
        "delivered": coach_f1_by_season(teams, all_years, COACH_POLICIES["delivered"], picks=True),
        "known_only": coach_f1_by_season(teams, all_years, COACH_POLICIES["known_only"], picks=True),
        "final": coach_f1_by_season(teams, all_years, lambda train, test: COACH_MODELS["final"](train, test, "coach_change_any")),
    }
    for period, years in {**PERIODS, "all": all_years}.items():
        rows.append(significance_row("(a)", "final vs last_season", period, "rank_error",
                                     final[years], last[years], lower_is_better=True))
        rows.append(significance_row("(b)", "delivered vs known_only", period, "f1",
                                     f1["delivered"][years], f1["known_only"][years], lower_is_better=False))
        rows.append(significance_row("(b)", "best model (final) vs known_only", period, "f1",
                                     f1["final"][years], f1["known_only"][years], lower_is_better=False))
    return rows


# ---------- 12. Pesos ----------

def weights_figures(teams):
    FIGURES.mkdir(parents=True, exist_ok=True)
    model = linear(Ridge(alpha=RIDGE_ALPHA)).fit(teams[TEAM_FEATURES], teams["pts_pct"])
    weights = pd.Series(model[-1].coef_, TEAM_FEATURES).sort_values()
    ax = weights.plot.barh(figsize=(7, 6), title=f"Coeficientes padronizados do Ridge (alpha={RIDGE_ALPHA}) - alvo pts_pct")
    ax.set(xlabel="coeficiente (features padronizadas)")
    plt.tight_layout()
    plt.savefig(FIGURES / "a_pesos_ridge.png", dpi=150, bbox_inches="tight")
    plt.close()
    return weights


# ---------- 13. Ablação do plantel revelado ----------

def ridge_blend(train, test, features, alpha=RIDGE_ALPHA, blend=BLEND_RIDGE):
    model = linear(Ridge(alpha=alpha)).fit(train[features], train["pts_pct"])
    return blend * model.predict(test[features]) + (1 - blend) * last_season_points(test)


def ablation_rows(teams):
    variants = {"full model": TEAM_FEATURES}
    for name, removed in [("without new_players, core_games", ROSTER_MINIMAL),
                          ("without player-roster features", ROSTER_PLAYERS),
                          ("without roster and goalie features", ROSTER_ALL)]:
        variants[name] = [f for f in TEAM_FEATURES if f not in removed]
    rows = []
    for period, years in PERIODS.items():
        for name, features in variants.items():
            scores = ranking_scores(walk_forward(teams, years, lambda train, test: ridge_blend(train, test, features)))
            rows.append({"variant": name, "period": period, "n_features": len(features), **scores})
        scores = ranking_scores(walk_forward(teams, years, POINTS_MODELS["last_season"]))
        rows.append({"variant": "last_season (baseline)", "period": period, "n_features": 0, **scores})
    check = pd.read_csv(OUTPUT / "roster_check.csv", index_col=0)
    for rule, row in check.iterrows():
        rows.append({"variant": f"roster rule {rule}", "period": "selection", "n_features": len(TEAM_FEATURES),
                     "spearman": row["selection_spearman"], "rank_error": row["selection_rank_error"],
                     "playoff_hits": row["selection_playoff_hits"], "pts_pct_error": row["selection_pts_pct_error"]})
    return pd.DataFrame(rows)


# ---------- 14. Afinação (apenas anos de seleção) ----------

def tuning_rows(teams):
    years = config.SELECTION_YEARS
    ridge, last = {}, None
    for alpha in RIDGE_GRID:
        season = walk_forward(teams, years, lambda train, test: ridge_blend(train, test, TEAM_FEATURES, alpha, 1.0))
        ridge[alpha] = season
    last = walk_forward(teams, years, POINTS_MODELS["last_season"])

    def blended(alpha, blend):
        season = ridge[alpha].copy()
        season["prediction"] = blend * ridge[alpha]["prediction"] + (1 - blend) * last["prediction"]
        return season

    rows = []
    for alpha in RIDGE_GRID:
        rows.append({"grid": "RIDGE_ALPHA", "value": alpha, "chosen": alpha == RIDGE_ALPHA,
                     **ranking_scores(blended(alpha, BLEND_RIDGE))})
    for blend in BLEND_GRID:
        rows.append({"grid": "BLEND_RIDGE", "value": blend, "chosen": blend == BLEND_RIDGE,
                     **ranking_scores(blended(RIDGE_ALPHA, blend))})
    return rows


def mark_winners(table):
    # Vencedor da grelha: menor rank_error na seleção (desempate: menor pts_pct_error; para o PIM, menor mae)
    table = table.copy()
    table["winner"] = False
    for _, group in table.groupby("grid"):
        keys = ["rank_error", "pts_pct_error"] if "rank_error" in group and group["rank_error"].notna().any() else ["mae_rookies"]
        table.loc[group.sort_values(keys).index[0], "winner"] = True
    return table


# ---------- 19. Análise de erros de (a) ----------

def reasons(row):
    notes = []
    swing = row["pts_pct"] - row["last_pts_pct"]
    if abs(swing) >= 0.08:
        notes.append(f"{'rose' if swing > 0 else 'fell'} {abs(swing):.2f} pts% vs last season")
    if row["new_players"] >= 0.35:
        notes.append(f"many new players ({row['new_players']:.0%})")
    if row["returning"] <= 0.5:
        notes.append(f"low returning share ({row['returning']:.0%})")
    if row["coach_new"] == 1:
        notes.append("new coach")
    return "; ".join(notes) or "no obvious signal"


def rank_error_analysis(teams):
    season = walk_forward(teams, config.HOLDOUT_YEARS, POINTS_MODELS[FINAL_A])
    season["predicted_rank"] = conference_ranking(season, "prediction")["rank"]
    season["true_rank"] = conference_ranking(season, "Pts", tiebreak="official")["rank"]
    season["last_season_rank"] = conference_ranking(season.assign(last=season["last_pts_pct"].fillna(0.5)), "last")["rank"]
    season["rank_miss"] = season["predicted_rank"] - season["true_rank"]
    season["reasons"] = season.apply(reasons, axis=1)
    columns = ["year", "confID", "tmID", "name", "true_rank", "predicted_rank", "rank_miss", "last_season_rank",
               "last_pts_pct", "pts_pct", "prediction", "new_players", "returning", "coach_new", "reasons"]
    table = season.reindex(season["rank_miss"].abs().sort_values(ascending=False).index)[columns]
    table = table.rename(columns={"prediction": "predicted_pts_pct"})
    return table


def rank_error_figure(table, top=15):
    top_misses = table.head(top).iloc[::-1]
    labels = [f"{r.year} {r.tmID} ({r.confID[:1]}) - last season rank {r.last_season_rank}" for r in top_misses.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = ["tab:red" if miss > 0 else "tab:blue" for miss in top_misses["rank_miss"]]
    ax.barh(labels, top_misses["rank_miss"], color=colors)
    for position, row in enumerate(top_misses.itertuples()):
        ax.text(row.rank_miss + (0.2 if row.rank_miss > 0 else -0.2), position, f"{row.true_rank} -> {row.predicted_rank}: {row.reasons}",
                va="center", ha="left" if row.rank_miss > 0 else "right", fontsize=7)
    ax.axvline(0, color="grey")
    ax.set(xlim=(-16, 16), xlabel="predicted rank - true rank (positive = team predicted too low in the table)",
           title="Largest rank misses on holdout (final model; label: true -> predicted rank)")
    plt.tight_layout()
    plt.savefig(FIGURES / "a_maiores_erros_ranking_holdout.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    dev = load_dev()
    teams = build_dataset(dev, training_years(dev))
    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    significance = pd.DataFrame(significance_rows(teams) + significance_rows_pim())
    significance.to_csv(OUTPUT / "validation_significance.csv", index=False)
    print("\nSignificância por época (diferença > 0 favorece o primeiro modelo; (c): ver nota sobre independência)\n"
          f"{significance.round(4).to_string(index=False)}")

    weights = weights_figures(teams)
    print(f"\nCoeficientes padronizados do Ridge final (a)\n{weights.round(4).to_string()}")

    ablation = ablation_rows(teams)
    ablation.to_csv(OUTPUT / "validation_ablation_roster.csv", index=False)
    print(f"\nAblação do plantel revelado\n{ablation.round(4).to_string(index=False)}")

    tuning = mark_winners(pd.concat([pd.DataFrame(tuning_rows(teams)), pd.DataFrame(rookie_loss_rows())], ignore_index=True))
    tuning.to_csv(OUTPUT / "validation_tuning.csv", index=False)
    print(f"\nAfinação (anos de seleção)\n{tuning.round(4).to_string(index=False)}")
    for _, row in tuning[tuning["winner"] & ~tuning["chosen"]].iterrows():
        print(f"AVISO: na grelha {row['grid']} o vencedor na seleção ({row['value']}) difere do valor entregue")

    errors = rank_error_analysis(teams)
    errors.to_csv(OUTPUT / "validation_ranking_errors_holdout.csv", index=False)
    rank_error_figure(errors)
    print(f"\nMaiores erros de ranking no holdout\n{errors.head(15).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
