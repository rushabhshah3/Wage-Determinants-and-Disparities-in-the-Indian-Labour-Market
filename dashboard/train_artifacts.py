"""Train, evaluate, and cache production model and statistical artifacts."""

import os
import time
import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from dashboard.config import CPI_INDEX, EDU_YEARS

DEFAULT_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "clean_data",
    "PLFS_2021_2025_Clean.csv",
)
DEFAULT_BUNDLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "wage_predictor_bundle.joblib",
)


def build_and_save_bundle(
    csv_path: str = DEFAULT_CSV_PATH,
    bundle_path: str = DEFAULT_BUNDLE_PATH,
) -> dict:
    """Fit OLS + ML models cleanly and save compressed bundle for instant app startup."""
    t0 = time.time()
    df = pd.read_csv(csv_path)
    df["Is_Female"] = (df["Gender"] == "Female").astype(int)
    df["Is_Urban"] = (df["Sector"] == "Urban").astype(int)

    ols_formula = (
        "Log_Real_Hourly_Wage ~ Schooling_Years + Experience + Experience_Sq "
        "+ Is_Female + Is_Urban + Weekly_Hours + C(Year) + C(State)"
    )
    ols_fit = smf.ols(ols_formula, data=df).fit()
    key_vars = ["Schooling_Years", "Experience", "Is_Female", "Is_Urban", "Weekly_Hours"]
    impact_labels = [
        "Each +1 Year of Education",
        "Each +1 Year Career Exp (Base)",
        "Being Female (Equal Controls)",
        "Working in Urban Sector",
        "Each +1 Extra Weekly Hour",
    ]
    ols_table = pd.DataFrame(
        {
            "Driver": impact_labels,
            "OLS_Coef": ols_fit.params[key_vars].values,
            "Pct_Wage_Impact": (np.exp(ols_fit.params[key_vars].values) - 1) * 100,
            "p_value": ols_fit.pvalues[key_vars].values,
        }
    )
    peak_exp_yrs = float(-ols_fit.params["Experience"] / (2 * ols_fit.params["Experience_Sq"]))

    features = [
        "Year",
        "State",
        "Sector",
        "Gender",
        "Schooling_Years",
        "Experience",
        "Experience_Sq",
        "Weekly_Hours",
    ]
    X = pd.get_dummies(df[features], columns=["State", "Sector", "Gender"], drop_first=True, dtype=int)
    y = df["Log_Real_Hourly_Wage"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=50, max_depth=12, n_jobs=-1, random_state=42
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=150, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42
        ),
    }

    bench_rows = []
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test)
        med_pct_err = float(
            np.median(np.abs(np.exp(y_test) - np.exp(preds)) / np.exp(y_test) * 100)
        )
        bench_rows.append(
            {
                "Model": name,
                "Test_R2": round(float(r2_score(y_test, preds)), 4),
                "Test_RMSE_Log": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                "Test_MAE_Log": round(float(mean_absolute_error(y_test, preds)), 4),
                "Median_Error_Pct": round(med_pct_err, 1),
            }
        )

    xgb_model = models["XGBoost Regressor"]
    test_preds = xgb_model.predict(X_test)
    base_r2 = float(r2_score(y_test, test_preds))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_test))
    logical_groups = {
        "Education (Schooling Yrs)": ["Schooling_Years"],
        "Career Experience (Yrs)": ["Experience", "Experience_Sq"],
        "Weekly Work Hours": ["Weekly_Hours"],
        "Gender (Male vs Female)": ["Gender_Male"],
        "State / Geography (36 States)": [c for c in X.columns if c.startswith("State_")],
        "Sector (Urban vs Rural)": ["Sector_Urban"],
        "Survey Year (2021-2025)": ["Year"],
    }
    group_importance = []
    for label, cols in logical_groups.items():
        Xp = X_test.copy()
        for c in cols:
            Xp[c] = Xp[c].to_numpy()[perm]
        drop = base_r2 - float(r2_score(y_test, xgb_model.predict(Xp)))
        group_importance.append({"Feature_Group": label, "R2_Drop": round(drop, 4)})
    group_imp_df = pd.DataFrame(group_importance).sort_values("R2_Drop", ascending=True)

    eval_df = pd.DataFrame({"Actual_INR": np.exp(y_test), "Pred_INR": np.exp(test_preds)})
    eval_df["Decile"] = pd.qcut(eval_df["Pred_INR"], 10, labels=[f"D{i}" for i in range(1, 11)])
    decile_df = (
        eval_df.groupby("Decile", observed=True)[["Actual_INR", "Pred_INR"]]
        .median()
        .reset_index()
        .round(2)
    )

    state_medians = (
        df.groupby("State")["Monthly_Salary"]
        .median()
        .round(0)
        .astype(int)
        .to_dict()
    )
    sorted_real_wages = np.sort(df["Real_Hourly_Wage"].to_numpy(dtype=np.float32))

    bundle = {
        "xgb_model": xgb_model,
        "feature_columns": list(X.columns),
        "ols_r2": float(ols_fit.rsquared),
        "peak_exp_yrs": peak_exp_yrs,
        "ols_table": ols_table,
        "benchmark_df": pd.DataFrame(bench_rows),
        "group_imp_df": group_imp_df,
        "decile_df": decile_df,
        "state_medians": state_medians,
        "sorted_real_wages": sorted_real_wages,
        "cpi_index": CPI_INDEX,
        "edu_years": EDU_YEARS,
    }

    os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    print(
        f"Saved {bundle_path} ({os.path.getsize(bundle_path):,} bytes) in {time.time() - t0:.1f}s"
    )
    return bundle


if __name__ == "__main__":
    build_and_save_bundle()
