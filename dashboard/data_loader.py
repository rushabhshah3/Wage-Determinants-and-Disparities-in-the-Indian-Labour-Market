"""Cached data loading, KPI summaries, GeoJSON loading, and fast XGBoost inference."""

import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.config import (
    BENCHMARK_STATES,
    CAREER_BINS,
    CAREER_LABELS,
    CPI_INDEX,
    DAY_HOUR_COLS,
    EDU_YEARS,
    HOURS_BINS,
    HOURS_LABELS,
    STATE_COORDS,
)
from dashboard.train_artifacts import DEFAULT_BUNDLE_PATH, DEFAULT_CSV_PATH, build_and_save_bundle

GEOJSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "india_states.geojson")


@st.cache_data(show_spinner="Loading national wage dataset...")
def load_clean_data(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load clean PLFS dataset with optimized memory dtypes and derived analysis bins."""
    dtypes = {
        "Year": "int16",
        "State": "category",
        "Sector": "category",
        "Gender": "category",
        "Age": "int16",
        "Education": "category",
        "Monthly_Salary": "float32",
        "Weekly_Hours": "float32",
        "Hourly_Wage": "float32",
        "CPI": "float32",
        "Real_Hourly_Wage": "float32",
        "Schooling_Years": "int16",
        "Experience": "int16",
        "Experience_Sq": "float32",
        "Log_Real_Hourly_Wage": "float32",
        **{col: "float32" for col in DAY_HOUR_COLS},
    }
    df = pd.read_csv(csv_path, dtype=dtypes)
    df["Real_Monthly_Salary"] = (df["Monthly_Salary"] / df["CPI"]) * 100.0
    df["Career_Stage"] = pd.cut(
        df["Experience"], bins=CAREER_BINS, labels=CAREER_LABELS, right=False
    )
    df["Hours_Tier"] = pd.cut(
        df["Weekly_Hours"], bins=HOURS_BINS, labels=HOURS_LABELS, right=False
    )
    df["Is_Female"] = (df["Gender"] == "Female").astype("int8")
    df["Is_Urban"] = (df["Sector"] == "Urban").astype("int8")
    return df


@st.cache_resource(show_spinner="Loading India state map boundaries...")
def load_india_geojson(path: str = GEOJSON_PATH) -> dict:
    """Load compact offline 36-state India GeoJSON."""
    with open(path, "r") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading predictive model...")
def load_model_bundle(bundle_path: str = DEFAULT_BUNDLE_PATH) -> dict:
    """Load pre-trained model artifacts or generate if absent."""
    if not os.path.exists(bundle_path):
        return build_and_save_bundle(bundle_path=bundle_path)
    return joblib.load(bundle_path)


def compute_state_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-state wage metrics, urban shares, gender gap, and coordinates."""
    base = (
        df.groupby("State", observed=True)
        .agg(
            Workers=("Real_Hourly_Wage", "count"),
            Median_Monthly_INR=("Monthly_Salary", "median"),
            Median_Hourly_INR=("Real_Hourly_Wage", "median"),
            Mean_Hourly_INR=("Real_Hourly_Wage", "mean"),
            Avg_Schooling_Yrs=("Schooling_Years", "mean"),
            Urban_Share_Pct=("Is_Urban", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
    )

    gen = (
        df.groupby(["State", "Gender"], observed=True)["Real_Hourly_Wage"]
        .median()
        .unstack()
        .reset_index()
    )
    if "Male" in gen.columns and "Female" in gen.columns:
        gen["Gender_Gap_Pct"] = ((1 - gen["Female"] / gen["Male"]) * 100).round(1)
        base = base.merge(
            gen[["State", "Male", "Female", "Gender_Gap_Pct"]].rename(
                columns={"Male": "Male_Hourly_INR", "Female": "Female_Hourly_INR"}
            ),
            on="State",
            how="left",
        )
    else:
        base["Male_Hourly_INR"] = np.nan
        base["Female_Hourly_INR"] = np.nan
        base["Gender_Gap_Pct"] = np.nan

    base["State"] = base["State"].astype(str)
    base["Lat"] = base["State"].map(lambda s: STATE_COORDS.get(s, (22.0, 79.0))[0])
    base["Lon"] = base["State"].map(lambda s: STATE_COORDS.get(s, (22.0, 79.0))[1])
    return base.sort_values("Median_Hourly_INR", ascending=False).reset_index(drop=True)


def _encode_profiles(bundle: dict, profiles: list[dict]) -> pd.DataFrame:
    """Encode a batch of worker profiles cleanly to match XGBoost training columns."""
    rows = []
    for p in profiles:
        school_yrs = EDU_YEARS[p["education"]]
        exp = max(0, int(p["age"]) - school_yrs - 6)
        rows.append(
            {
                "Year": int(p.get("year", 2025)),
                "State": p["state"],
                "Sector": p["sector"],
                "Gender": p["gender"],
                "Schooling_Years": school_yrs,
                "Experience": exp,
                "Experience_Sq": exp ** 2,
                "Weekly_Hours": float(p["weekly_hours"]),
            }
        )
    raw_df = pd.DataFrame(rows)
    enc = pd.get_dummies(raw_df, columns=["State", "Sector", "Gender"], dtype=int)
    return enc.reindex(columns=bundle["feature_columns"], fill_value=0)


def predict_batch_profiles(bundle: dict, profiles: list[dict]) -> list[dict]:
    """Predict expected nominal/real wages and percentile ranks for a list of profiles."""
    X_ready = _encode_profiles(bundle, profiles)
    log_preds = bundle["xgb_model"].predict(X_ready)
    sorted_wages = bundle["sorted_real_wages"]
    state_medians = bundle["state_medians"]

    results = []
    for prof, log_p in zip(profiles, log_preds):
        yr = int(prof.get("year", 2025))
        cpi = float(CPI_INDEX[yr])
        pred_real_hr = float(np.exp(log_p))
        pred_nom_hr = pred_real_hr * (cpi / 100.0)
        hrs = float(prof["weekly_hours"])
        pred_monthly = pred_nom_hr * hrs * 4.33
        nat_pct = float(np.searchsorted(sorted_wages, pred_real_hr) / len(sorted_wages) * 100.0)
        state_med = int(state_medians.get(prof["state"], 15000))
        vs_state_pct = ((pred_monthly / state_med) - 1.0) * 100.0 if state_med > 0 else 0.0

        results.append(
            {
                **prof,
                "Expected_Hourly_INR": round(pred_nom_hr, 2),
                "Expected_Real_Hourly_2021": round(pred_real_hr, 2),
                "Expected_Monthly_INR": int(round(pred_monthly)),
                "State_Median_Monthly_INR": state_med,
                "Vs_State_Median_Pct": round(vs_state_pct, 1),
                "National_Percentile": round(nat_pct, 1),
            }
        )
    return results


def build_state_comparison(
    bundle: dict,
    selected_state: str,
    age: int,
    education: str,
    weekly_hours: int,
    year: int,
) -> pd.DataFrame:
    """Compare identical worker profile across top 10 benchmark states plus selected state."""
    states = list(BENCHMARK_STATES)
    if selected_state not in states:
        states.insert(0, selected_state)

    profiles = []
    for st_name in states:
        for sec, gen in [("Urban", "Male"), ("Urban", "Female"), ("Rural", "Male")]:
            profiles.append(
                {
                    "state": st_name,
                    "sector": sec,
                    "gender": gen,
                    "age": age,
                    "education": education,
                    "weekly_hours": weekly_hours,
                    "year": year,
                }
            )
    preds = pd.DataFrame(predict_batch_profiles(bundle, profiles))
    preds["Profile"] = preds["sector"] + " " + preds["gender"]
    pivoted = (
        preds.pivot(index="state", columns="Profile", values="Expected_Monthly_INR")
        .reindex(states)
        .sort_values("Urban Male", ascending=True)
    )
    return pivoted
