import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import TEAM_FEATURES

COACH_FEATURES = [
    "last_pts_pct", "pts_pct_2y", "pts_pct_trend", "last_made_playoff", "returning", "core_age",
    "coach_win_pct", "coach_vs_team", "coach_seasons", "coach_times_fired", "coach_tenure",
    "recent_coaches", "last_coach_change", "coach_new",
]

# Escolhidos so com os anos de selecao
RIDGE_ALPHA = 100
BLEND_RIDGE = 0.75


def linear(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def forest(model):
    return make_pipeline(SimpleImputer(strategy="median"), model)


def last_season_points(teams):
    return teams["last_pts_pct"].fillna(0.5).to_numpy()


def ridge_points(train, test):
    model = linear(Ridge(alpha=RIDGE_ALPHA)).fit(train[TEAM_FEATURES], train["pts_pct"])
    return model.predict(test[TEAM_FEATURES])


def forest_points(train, test):
    model = forest(RandomForestRegressor(500, min_samples_leaf=10, max_features=0.3, random_state=0))
    return model.fit(train[TEAM_FEATURES], train["pts_pct"]).predict(test[TEAM_FEATURES])


def boosting_points(train, test):
    model = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03, max_iter=150, random_state=0)
    return model.fit(train[TEAM_FEATURES], train["pts_pct"]).predict(test[TEAM_FEATURES])


def final_points(train, test):
    return BLEND_RIDGE * ridge_points(train, test) + (1 - BLEND_RIDGE) * last_season_points(test)


POINTS_MODELS = {
    "last_season": lambda train, test: last_season_points(test),
    "ridge": ridge_points,
    "random_forest": forest_points,
    "hist_gradient_boosting": boosting_points,
    "final (ridge + last_season)": final_points,
}


def worst_teams(train, test, target):
    return 1 - last_season_points(test)


def logistic_coach(train, test, target, C=0.1):
    model = linear(LogisticRegression(C=C, class_weight="balanced", max_iter=1000))
    return model.fit(train[COACH_FEATURES], train[target]).predict_proba(test[COACH_FEATURES])[:, 1]


def forest_coach(train, test, target):
    model = forest(RandomForestClassifier(500, min_samples_leaf=10, max_features=0.3,
                                          class_weight="balanced_subsample", random_state=0))
    return model.fit(train[COACH_FEATURES], train[target]).predict_proba(test[COACH_FEATURES])[:, 1]


def boosting_coach(train, test, target):
    model = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=100,
                                           min_samples_leaf=30, random_state=0)
    return model.fit(train[COACH_FEATURES], train[target]).predict_proba(test[COACH_FEATURES])[:, 1]


def off_first(model):
    # Mudanças na pré-época são conhecidas (treinador de abertura): vão à frente; as restantes por modelo de meio de época
    def predict(train, test, target):
        if target == "coach_change_mid":
            return model(train, test, target)
        return test["coach_new"].fillna(0).to_numpy() + model(train, test, "coach_change_mid")
    return predict


FINAL_COACH = {"coach_change_mid": worst_teams, "coach_change_any": off_first(boosting_coach)}


def final_coach(train, test, target):
    return FINAL_COACH[target](train, test, target)


COACH_MODELS = {
    "worst_teams": worst_teams,
    "logistic": logistic_coach,
    "random_forest": forest_coach,
    "hist_gradient_boosting": boosting_coach,
    "off_first + worst_teams": off_first(worst_teams),
    "off_first + logistic": off_first(logistic_coach),
    "off_first + hist_gradient_boosting": off_first(boosting_coach),
    "final": final_coach,
}


def expected_changes(train, n_teams, target):
    return round(train.groupby("year")[target].mean().mean() * n_teams)


def pick_changes(probabilities, how_many):
    return (probabilities.rank(ascending=False, method="first") <= how_many).astype(int)


# Políticas de (b) que devolvem diretamente 0/1 (sem pontuações): alvo coach_change_any
def known_changes(test):
    return test["coach_new"].fillna(0).astype(int)


def known_only(train, test):
    return known_changes(test).to_numpy()


def delivered(train, test):
    # Regra entregue: mudanças já conhecidas na pré-época + as k de meio de época mais fracas entre todas as equipas
    k = expected_changes(train, len(test), "coach_change_mid")
    scores = pd.Series(worst_teams(train, test, None), index=test.index)
    return (pick_changes(scores, k) | known_changes(test)).astype(int)


def excl_known(train, test):
    # Como a anterior, mas as k de meio de época escolhem-se só entre as equipas sem mudança conhecida
    k = expected_changes(train, len(test), "coach_change_mid")
    scores = pd.Series(worst_teams(train, test, None), index=test.index)
    scores[known_changes(test) == 1] = -1
    return (pick_changes(scores, k) | known_changes(test)).astype(int)


COACH_POLICIES = {"known_only": known_only, "delivered": delivered, "excl_known": excl_known}
