from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import TEAM_FEATURES

COACH_FEATURES = [
    "last_pts_pct", "pts_pct_2y", "last_made_playoff", "returning", "core_age",
    "coach_win_pct", "coach_seasons", "coach_times_fired", "coach_tenure", "recent_coaches",
]


def linear(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def forest(model):
    return make_pipeline(SimpleImputer(strategy="median"), model)


def last_season_points(teams):
    return teams["last_pts_pct"].fillna(0.5).to_numpy()


def ridge_points(train, test):
    model = linear(Ridge(alpha=10)).fit(train[TEAM_FEATURES], train["pts_pct"])
    return model.predict(test[TEAM_FEATURES])


def forest_points(train, test):
    model = forest(RandomForestRegressor(500, min_samples_leaf=5, max_features=0.5, random_state=0))
    return model.fit(train[TEAM_FEATURES], train["pts_pct"]).predict(test[TEAM_FEATURES])


def final_points(train, test):
    return (ridge_points(train, test) + last_season_points(test)) / 2


POINTS_MODELS = {
    "last_season": lambda train, test: last_season_points(test),
    "ridge": ridge_points,
    "random_forest": forest_points,
    "final (ridge + last_season)": final_points,
}


def worst_teams(train, test):
    return 1 - last_season_points(test)


def forest_coach(train, test):
    model = forest(RandomForestClassifier(500, min_samples_leaf=5, max_features=0.3,
                                          class_weight="balanced_subsample", random_state=0))
    return model.fit(train[TEAM_FEATURES], train["coach_change"]).predict_proba(test[TEAM_FEATURES])[:, 1]


def final_coach(train, test):
    model = linear(LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))
    return model.fit(train[COACH_FEATURES], train["coach_change"]).predict_proba(test[COACH_FEATURES])[:, 1]


COACH_MODELS = {
    "worst_teams": worst_teams,
    "random_forest": forest_coach,
    "final (logistic)": final_coach,
}


def expected_changes(train, n_teams):
    return round(train.groupby("year")["coach_change"].mean().mean() * n_teams)


def pick_changes(probabilities, how_many):
    return (probabilities.rank(ascending=False, method="first") <= how_many).astype(int)
