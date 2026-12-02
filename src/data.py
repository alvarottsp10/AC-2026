from pathlib import Path

import pandas as pd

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


def read_tables(folder):
    return {name: pd.read_csv(Path(folder) / f"{name}.csv") for name in TABLES}


def only_nhl(tables):
    return {name: df[df["lgID"] == "NHL"] if "lgID" in df else df for name, df in tables.items()}


def load_dev():
    return only_nhl(read_tables(DEV_DIR))


def load_test(folder=TEST_DIR):
    return read_tables(folder)


def history(tables, year):
    return {name: df[df["year"] < year] if "year" in df else df for name, df in tables.items()}


def season_start(tables, year):
    start = {"Master": tables["Master"]}
    for name, columns in START_COLUMNS.items():
        df = tables[name]
        df = df[df["year"] == year]
        if "stint" in df:
            df = df[df["stint"] == 1]
        start[name] = df[columns]
    return start
