from pathlib import Path

import pandas as pd

from . import config

ROOT = Path(__file__).resolve().parents[1]
DEV_DIR = ROOT / "hockey_development_data"
TEST_DIR = ROOT / "hockey_test_data"

TABLES = ["Teams", "Coaches", "Scoring", "Goalies", "Master"]

START_COLUMNS = {
    "Teams": ["year", "lgID", "tmID", "franchID", "confID", "divID", "name"],
    "Coaches": ["coachID", "year", "tmID", "lgID"],
    "Scoring": ["playerID", "year", "tmID", "lgID", "pos"],
    "Goalies": ["playerID", "year", "tmID", "lgID"],
}


MASTER_COLUMNS = ["playerID", "coachID", "birthYear", "height", "weight", "shootCatch", "pos", "firstNHL"]


# Colunas obrigatorias nos ficheiros de teste; Coaches, Goalies e Master podem faltar (as features ficam em NaN)
REQUIRED = {
    "Teams": ["year", "tmID", "franchID", "confID"],
    "Coaches": ["coachID", "year", "tmID"],
    "Scoring": ["playerID", "year", "tmID"],
    "Goalies": ["playerID", "year", "tmID"],
    "Master": ["playerID", "birthYear"],
}
OPTIONAL_TABLES = ["Coaches", "Goalies", "Master"]


def read_tables(folder):
    tables = {}
    for name in TABLES:
        file = Path(folder) / f"{name}.csv"
        tables[name] = pd.read_csv(file) if file.exists() else pd.DataFrame()
    master = tables["Master"]
    tables["Master"] = master[[c for c in MASTER_COLUMNS if c in master]]
    return tables


def check_schema(tables, folder=""):
    problems = []
    for name, columns in REQUIRED.items():
        df = tables[name]
        if df.empty and not len(df.columns):
            if name not in OPTIONAL_TABLES:
                problems.append(f"{name}.csv em falta")
            continue
        missing = [c for c in columns if c not in df]
        if missing:
            problems.append(f"{name}.csv sem colunas {missing}")
    if problems:
        raise ValueError(f"Dados de teste invalidos em {folder}: " + "; ".join(problems))


def only_nhl(tables):
    return {name: df[df["lgID"] == "NHL"] if "lgID" in df else df for name, df in tables.items()}


def with_columns(df, columns):
    return df.reindex(columns=list(dict.fromkeys([*df.columns, *columns])))


def load_dev():
    return only_nhl(read_tables(DEV_DIR))


def load_test(folder=TEST_DIR):
    tables = read_tables(folder)
    check_schema(tables, folder)
    return only_nhl(tables)


def history(tables, year):
    return {name: df[df["year"] < year] if "year" in df else df for name, df in tables.items()}


def opening_roster(df, prior, rule, min_gp):
    if rule == "all" or "GP" not in df:
        return df
    if rule == "prior":
        return df[df["playerID"].isin(set(prior))]
    games = df.groupby("playerID")["GP"].transform("sum")
    keep = games >= min_gp
    if rule == "gp_or_prior":
        keep |= df["playerID"].isin(set(prior))
    return df[keep]


def season_start(tables, year, filter_roster=True, rule=None, min_gp=None):
    rule = rule or config.ROSTER_RULE
    min_gp = config.ROSTER_MIN_GP if min_gp is None else min_gp
    start = {"Master": with_columns(tables["Master"], ["playerID", "birthYear", "pos"])}
    for name, columns in START_COLUMNS.items():
        df = with_columns(tables[name], ["year"])
        prior = df.loc[df["year"] < year, "playerID"].unique() if "playerID" in df else []
        df = df[df["year"] == year]
        if filter_roster and name in ("Scoring", "Goalies"):
            df = opening_roster(df, prior, rule, min_gp)
        if "stint" in df:
            df = df[df["stint"] == 1]
        start[name] = with_columns(df, columns)[columns].copy()
    if start["Scoring"]["pos"].isna().all():
        pos = start["Master"].drop_duplicates("playerID").set_index("playerID")["pos"]
        start["Scoring"]["pos"] = start["Scoring"]["playerID"].map(pos)
    start["Teams"]["name"] = start["Teams"]["name"].fillna(start["Teams"]["tmID"])
    return start
