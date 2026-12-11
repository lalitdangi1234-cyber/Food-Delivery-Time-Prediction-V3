
from pathlib import Path
import json
import hashlib
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

REPORT_DIR = BASE_DIR / "reports" / "v3"

MODEL_DIR = BASE_DIR / "models"

FINAL_MODEL_PATH = (
    MODEL_DIR / "food_delivery_v3_model.pkl"
)

FINAL_REPORT_PATH = (
    REPORT_DIR / "final_evaluation_v3.json"
)

TARGET = "delivery_time_min"

FEATURES = [
    "delivery_person_age",
    "delivery_person_rating",
    "distance_km",
    "restaurant_preparation_time_min",
    "traffic_level",
    "weather",
    "vehicle_type",
    "order_hour",
    "is_weekend",
    "is_festival",
    "multiple_deliveries"
]

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Prevent accidental repeated final evaluation.

if FINAL_REPORT_PATH.exists() or FINAL_MODEL_PATH.exists():
    raise RuntimeError(
        "Final evaluation already exists or was interrupted. "
        "Review existing artifacts before rerunning."
    )

print("=" * 75)
print("FOOD DELIVERY V3.0 - FINAL MODEL EVALUATION")
print("=" * 75)

# ==========================================
# 2. LOAD FROZEN MODEL SELECTION
# ==========================================

with open(
    REPORT_DIR / "model_selection_v3.json",
    encoding="utf-8"
) as file:

    selection = json.load(file)

assert selection["test_used"] is False

winner = selection["selected_candidate"]

candidate_path = (
    BASE_DIR / selection["selected_model_path"]
)

selected_pipeline = joblib.load(candidate_path)

assert list(
    selected_pipeline.feature_names_in_
) == FEATURES

assert (
    selected_pipeline.named_steps["model"].get_params()
    == selection["selected_hyperparameters"]
)

print("Selected model:", winner["Model"])
print("Selected variant:", winner["Variant"])
print("Selection metric: Validation MAE")
print("Hyperparameters: FROZEN")

# ==========================================
# 3. LOAD DEVELOPMENT DATA
# ==========================================

train = pd.read_csv(
    DATA_DIR / "food_delivery_train.csv"
)

validation = pd.read_csv(
    DATA_DIR / "food_delivery_validation.csv"
)

assert len(train) == 7000
assert len(validation) == 1500

assert set(train["order_id"]).isdisjoint(
    validation["order_id"]
)

development = pd.concat(
    [train, validation],
    ignore_index=True
)

X_dev = development[FEATURES].copy()

y_dev = development[TARGET].copy()

assert len(X_dev) == 8500

assert development["order_id"].is_unique

assert X_dev.isnull().sum().sum() == 0

assert TARGET not in X_dev.columns
assert "order_id" not in X_dev.columns

print("\nDEVELOPMENT DATA")

print("Original training records:", len(train))
print("Original validation records:", len(validation))
print("Combined records:", len(development))
print("Input features:", len(FEATURES))

# ==========================================
# 4. REFIT FINAL MODEL
# ==========================================

print("\nREFITTING FINAL MODEL...")

start_time = time.perf_counter()

final_model = clone(selected_pipeline)

final_model.fit(
    X_dev,
    y_dev
)

training_time = (
    time.perf_counter() - start_time
)

assert list(
    final_model.feature_names_in_
) == FEATURES

print("Final model training completed.")

print(
    "Training time:",
    round(training_time, 2),
    "seconds"
)

# ==========================================
# 5. SAVE FINAL MODEL BEFORE TEST EVALUATION
# ==========================================

joblib.dump(
    final_model,
    FINAL_MODEL_PATH,
    compress=3
)

model_hash = hashlib.sha256(
    FINAL_MODEL_PATH.read_bytes()
).hexdigest()

print("\nFinal model saved:", FINAL_MODEL_PATH)

print(
    "Model size:",
    round(
        FINAL_MODEL_PATH.stat().st_size / 1024,
        2
    ),
    "KB"
)

# ==========================================
# 6. LOAD FINAL TEST DATA
# ==========================================

print("\nLOADING RESERVED TEST DATASET")

test = pd.read_csv(
    DATA_DIR / "food_delivery_test.csv"
)

assert len(test) == 1500

assert test["order_id"].is_unique

assert set(
    development["order_id"]
).isdisjoint(
    test["order_id"]
)

X_test = test[FEATURES].copy()

y_test = test[TARGET].copy()

assert X_test.isnull().sum().sum() == 0

assert np.isfinite(y_test).all()

assert (y_test > 0).all()

print("Test records:", len(X_test))

print("Development-test ID overlap: 0")

# ==========================================
# 7. GENERATE PREDICTIONS
# ==========================================

dev_pred = final_model.predict(X_dev)

test_pred = final_model.predict(X_test)

assert np.isfinite(dev_pred).all()

assert np.isfinite(test_pred).all()

# ==========================================
# 8. EVALUATION FUNCTION
# ==========================================

def evaluate(y_true, y_pred):

    return {

        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred
            )
        ),

        "mse": float(
            mean_squared_error(
                y_true,
                y_pred
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred
                )
            )
        ),

        "r2": float(
            r2_score(
                y_true,
                y_pred
            )
        ),

        "mape_pct": float(
            mean_absolute_percentage_error(
                y_true,
                y_pred
            ) * 100
        )
    }


dev_metrics = evaluate(
    y_dev,
    dev_pred
)

test_metrics = evaluate(
    y_test,
    test_pred
)

# ==========================================
# 9. MEDIAN BASELINE
# ==========================================

baseline = DummyRegressor(
    strategy="median"
)

baseline.fit(
    X_dev,
    y_dev
)

baseline_pred = baseline.predict(
    X_test
)

baseline_metrics = evaluate(
    y_test,
    baseline_pred
)

baseline_improvement = (

    (
        baseline_metrics["mae"]
        - test_metrics["mae"]
    )

    / baseline_metrics["mae"]

) * 100

# ==========================================
# 10. OVERFITTING ANALYSIS
# ==========================================

r2_gap = (
    dev_metrics["r2"]
    - test_metrics["r2"]
)

mae_gap = (
    test_metrics["mae"]
    - dev_metrics["mae"]
)

comparison = pd.DataFrame([

    {
        "Dataset": "Development",
        "Records": len(X_dev),
        **dev_metrics
    },

    {
        "Dataset": "Final Test",
        "Records": len(X_test),
        **test_metrics
    },

    {
        "Dataset": "Median Baseline Test",
        "Records": len(X_test),
        **baseline_metrics
    }
])

print("\n" + "=" * 75)
print("FINAL MODEL PERFORMANCE")
print("=" * 75)

print(
    comparison.round(4).to_string(
        index=False
    )
)

print("\nGENERALIZATION ANALYSIS")

print("Development R2:", round(dev_metrics["r2"], 4))

print("Test R2:", round(test_metrics["r2"], 4))

print("R2 gap:", round(r2_gap, 4))

print("MAE gap:", round(mae_gap, 4))

print(
    "Baseline MAE reduction:",
    round(baseline_improvement, 2),
    "%"
)

# ==========================================
# 11. PREDICTION ERROR ANALYSIS
# ==========================================

predictions = test.copy()

predictions["actual_delivery_time"] = (
    y_test.to_numpy()
)

predictions["predicted_delivery_time"] = (
    test_pred
)

predictions["residual"] = (
    y_test.to_numpy() - test_pred
)

predictions["absolute_error"] = (
    np.abs(
        predictions["residual"]
    )
)

absolute_errors = predictions[
    "absolute_error"
]

error_summary = {

    "within_5_minutes_pct": float(
        (absolute_errors <= 5).mean() * 100
    ),

    "within_10_minutes_pct": float(
        (absolute_errors <= 10).mean() * 100
    ),

    "within_15_minutes_pct": float(
        (absolute_errors <= 15).mean() * 100
    ),

    "median_absolute_error": float(
        absolute_errors.median()
    ),

    "p90_absolute_error": float(
        absolute_errors.quantile(0.90)
    ),

    "p95_absolute_error": float(
        absolute_errors.quantile(0.95)
    ),

    "maximum_absolute_error": float(
        absolute_errors.max()
    ),

    "mean_residual": float(
        predictions["residual"].mean()
    ),

    "non_positive_predictions": int(
        (test_pred <= 0).sum()
    )
}

print("\n" + "=" * 75)
print("PREDICTION ERROR ANALYSIS")
print("=" * 75)

for name, value in error_summary.items():

    print(
        name,
        ":",
        round(value, 4)
    )

print("\nTOP 10 LARGEST PREDICTION ERRORS")

print(
    predictions.nlargest(
        10,
        "absolute_error"
    )[[
        "distance_km",
        "traffic_level",
        "weather",
        "vehicle_type",
        "actual_delivery_time",
        "predicted_delivery_time",
        "absolute_error"
    ]].round(2).to_string(index=False)
)

# ==========================================
# 12. GROUP-WISE ERROR ANALYSIS
# ==========================================

group_reports = {}

group_features = [

    "traffic_level",

    "weather",

    "vehicle_type",

    "is_weekend",

    "is_festival",

    "multiple_deliveries"
]

for feature in group_features:

    rows = []

    for category, group in predictions.groupby(
        feature
    ):

        metrics = evaluate(
            group["actual_delivery_time"],
            group["predicted_delivery_time"]
        )

        rows.append({

            "Category": str(category),

            "Records": len(group),

            "MAE": metrics["mae"],

            "RMSE": metrics["rmse"],

            "R2": metrics["r2"]
        })

    group_df = pd.DataFrame(rows)

    group_reports[feature] = (
        group_df.to_dict(orient="records")
    )

    group_df.to_csv(
        REPORT_DIR / f"test_error_by_{feature}.csv",
        index=False
    )

    print("\nERROR ANALYSIS:", feature.upper())

    print(
        group_df.round(4).to_string(
            index=False
        )
    )

# ==========================================
# 13. EXTREME DELIVERY TIME ANALYSIS
# ==========================================

extreme_mask = (
    predictions["actual_delivery_time"] > 100
)

extreme_reports = []

for label, mask in [

    ("100 minutes or less", ~extreme_mask),

    ("Above 100 minutes", extreme_mask)

]:

    group = predictions.loc[mask]

    if len(group) > 0:

        metrics = evaluate(
            group["actual_delivery_time"],
            group["predicted_delivery_time"]
        )

        extreme_reports.append({

            "Group": label,

            "Records": len(group),

            "MAE": metrics["mae"],

            "RMSE": metrics["rmse"]
        })

extreme_df = pd.DataFrame(
    extreme_reports
)

print("\nEXTREME DELIVERY TIME ANALYSIS")

print(
    extreme_df.round(4).to_string(
        index=False
    )
)

extreme_df.to_csv(
    REPORT_DIR / "extreme_delivery_errors.csv",
    index=False
)

# ==========================================
# 14. FEATURE IMPORTANCE
# ==========================================

print("\nCALCULATING PERMUTATION IMPORTANCE...")

importance = permutation_importance(

    final_model,

    X_test,

    y_test,

    scoring="neg_mean_absolute_error",

    n_repeats=10,

    random_state=SEED,

    n_jobs=1
)

importance_df = pd.DataFrame({

    "Feature": FEATURES,

    "Importance": importance.importances_mean,

    "Importance_STD": importance.importances_std

}).sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)

print("\nFEATURE IMPORTANCE")

print(
    importance_df.round(4).to_string(
        index=False
    )
)

importance_df.to_csv(
    REPORT_DIR / "final_feature_importance.csv",
    index=False
)

# ==========================================
# 15. SAMPLE API PREDICTION
# ==========================================

sample = pd.DataFrame([{

    "delivery_person_age": 30,

    "delivery_person_rating": 3.7,

    "distance_km": 2.42,

    "restaurant_preparation_time_min": 15,

    "traffic_level": "Medium",

    "weather": "Rainy",

    "vehicle_type": "Motorcycle",

    "order_hour": 16,

    "is_weekend": "No",

    "is_festival": "No",

    "multiple_deliveries": "No"

}], columns=FEATURES)

sample_prediction = float(
    final_model.predict(sample)[0]
)

print("\nSAMPLE PREDICTION")

print(sample.to_string(index=False))

print(
    "Predicted delivery time:",
    round(sample_prediction, 1),
    "minutes"
)

# ==========================================
# 16. MODEL RELOAD VERIFICATION
# ==========================================

reloaded_model = joblib.load(
    FINAL_MODEL_PATH
)

reloaded_prediction = float(
    reloaded_model.predict(sample)[0]
)

assert np.isclose(
    sample_prediction,
    reloaded_prediction
)

print("\nModel reload verification: PASS")

# ==========================================
# 17. SAVE REPORTS
# ==========================================

comparison.to_csv(
    REPORT_DIR / "final_model_metrics.csv",
    index=False
)

predictions.to_csv(
    REPORT_DIR / "final_test_predictions.csv",
    index=False
)

report = {

    "project": "Food Delivery Time Prediction",

    "model_version": "3.0",

    "dataset_type": "Synthetic",

    "selected_model": winner["Model"],

    "selected_variant": winner["Variant"],

    "random_seed": SEED,

    "total_records": 10000,

    "original_training_records": 7000,

    "original_validation_records": 1500,

    "final_training_records": 8500,

    "testing_records": 1500,

    "input_features": FEATURES,

    "target": TARGET,

    "selection_metric": "Validation MAE",

    "selection_metrics": winner,

    "hyperparameters": (
        selection["selected_hyperparameters"]
    ),

    "development_metrics": dev_metrics,

    "test_metrics": test_metrics,

    "baseline_metrics": baseline_metrics,

    "baseline_improvement_pct": float(
        baseline_improvement
    ),

    "r2_gap": float(r2_gap),

    "mae_gap": float(mae_gap),

    "error_analysis": error_summary,

    "group_error_analysis": group_reports,

    "extreme_delivery_analysis": extreme_reports,

    "feature_importance": (
        importance_df.to_dict(
            orient="records"
        )
    ),

    "sample_input": (
        sample.to_dict(orient="records")[0]
    ),

    "sample_prediction_min": sample_prediction,

    "training_time_seconds": float(
        training_time
    ),

    "scikit_learn_version": sklearn.__version__,

    "model_path": str(
        FINAL_MODEL_PATH.relative_to(BASE_DIR)
    ),

    "model_size_bytes": (
        FINAL_MODEL_PATH.stat().st_size
    ),

    "model_sha256": model_hash,

    "model_reload_verified": True,

    "test_used_for_model_selection": False,

    "limitations": [

        "Evaluation is based on synthetic data.",

        "The simulation assumptions are not externally validated.",

        "Real-world prediction accuracy is not established.",

        "Extreme delivery conditions may produce larger errors.",

        "Test-set feature importance is descriptive only.",

        "The final test set must not be used for further tuning."

    ]
}

with open(
    FINAL_REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )

# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 75)

print("FINAL MODEL EVALUATION COMPLETED")

print("=" * 75)

print("Model:", winner["Model"])

print("Version: 3.0")

print("Final training records:", len(X_dev))

print("Test records:", len(X_test))

print("Test MAE:", round(test_metrics["mae"], 4))

print("Test RMSE:", round(test_metrics["rmse"], 4))

print("Test R2:", round(test_metrics["r2"], 4))

print(
    "Baseline improvement:",
    round(baseline_improvement, 2),
    "%"
)

print(
    "Within 5 minutes:",
    round(
        error_summary["within_5_minutes_pct"],
        2
    ),
    "%"
)

print(
    "Within 10 minutes:",
    round(
        error_summary["within_10_minutes_pct"],
        2
    ),
    "%"
)

print("R2 gap:", round(r2_gap, 4))

print(
    "Sample prediction:",
    round(sample_prediction, 1),
    "minutes"
)

print("Model reload: PASS")

print("\nFinal model:", FINAL_MODEL_PATH)

print("Evaluation report:", FINAL_REPORT_PATH)

print("\nNext phase: Model evaluation graphs")

print("=" * 75)
