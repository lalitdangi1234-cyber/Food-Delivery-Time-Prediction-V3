
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.model_selection import (
    KFold,
    cross_validate
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

REPORT_DIR = BASE_DIR / "reports" / "v3"

MODEL_DIR = BASE_DIR / "models" / "v3_candidates"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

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

NUMERIC_FEATURES = [
    "delivery_person_age",
    "delivery_person_rating",
    "distance_km",
    "restaurant_preparation_time_min",
    "order_hour"
]

CATEGORICAL_FEATURES = [
    "traffic_level",
    "weather",
    "vehicle_type",
    "is_weekend",
    "is_festival",
    "multiple_deliveries"
]

print("=" * 75)
print("FOOD DELIVERY V3.0 - MODEL TRAINING")
print("=" * 75)

# ==========================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ==========================================

train = pd.read_csv(
    DATA_DIR / "food_delivery_train.csv"
)

validation = pd.read_csv(
    DATA_DIR / "food_delivery_validation.csv"
)

X_train = train[FEATURES].copy()
y_train = train[TARGET].copy()

X_val = validation[FEATURES].copy()
y_val = validation[TARGET].copy()

assert len(X_train) == 7000
assert len(X_val) == 1500

assert TARGET not in X_train.columns
assert "order_id" not in X_train.columns

assert set(train["order_id"]).isdisjoint(
    validation["order_id"]
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", len(FEATURES))
print("Target:", TARGET)

print("Test dataset: NOT LOADED")

# ==========================================
# 3. NUMERICAL PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

# ==========================================
# 4. CATEGORICAL PREPROCESSING
# ==========================================

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="most_frequent"
        )
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

# ==========================================
# 5. COMBINED PREPROCESSOR
# ==========================================

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        NUMERIC_FEATURES
    ),
    (
        "categorical",
        categorical_pipeline,
        CATEGORICAL_FEATURES
    )
])

# ==========================================
# 6. MODEL CONFIGURATION
# ==========================================

models = {
    "Median Baseline": DummyRegressor(
        strategy="median"
    ),

    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(
        alpha=1.0
    ),

    "KNN Regressor": KNeighborsRegressor(
        n_neighbors=7,
        weights="distance",
        n_jobs=1
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=SEED
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.9,
        random_state=SEED
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED
    )
}

# ==========================================
# 7. CROSS VALIDATION CONFIGURATION
# ==========================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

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
        )
    }

# ==========================================
# 9. TRAIN AND EVALUATE ALL MODELS
# ==========================================

results = []

for index, (name, model) in enumerate(
    models.items(),
    start=1
):

    print("\n" + "=" * 75)

    print(
        f"MODEL {index}/{len(models)}: {name}"
    )

    print("=" * 75)

    start_time = time.perf_counter()

    pipeline = Pipeline([
        (
            "preprocessor",
            clone(preprocessor)
        ),
        (
            "model",
            clone(model)
        )
    ])

    # Cross-validation uses training data only.

    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    cv_mae = -cv_scores["test_mae"]

    cv_rmse = -cv_scores["test_rmse"]

    cv_r2 = cv_scores["test_r2"]

    # Fit on the complete training split.

    pipeline.fit(
        X_train,
        y_train
    )

    # Training predictions.

    train_pred = pipeline.predict(
        X_train
    )

    # Validation predictions.

    val_pred = pipeline.predict(
        X_val
    )

    assert np.isfinite(train_pred).all()
    assert np.isfinite(val_pred).all()

    train_metrics = evaluate(
        y_train,
        train_pred
    )

    val_metrics = evaluate(
        y_val,
        val_pred
    )

    r2_gap = (
        train_metrics["r2"]
        - val_metrics["r2"]
    )

    mae_gap = (
        val_metrics["mae"]
        - train_metrics["mae"]
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    filename = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".pkl"
    )

    model_path = MODEL_DIR / filename

    joblib.dump(
        pipeline,
        model_path,
        compress=3
    )

    result = {
        "Model": name,

        "Train_MAE": train_metrics["mae"],

        "Train_RMSE": train_metrics["rmse"],

        "Train_R2": train_metrics["r2"],

        "Validation_MAE": val_metrics["mae"],

        "Validation_RMSE": val_metrics["rmse"],

        "Validation_R2": val_metrics["r2"],

        "CV_MAE": float(cv_mae.mean()),

        "CV_MAE_STD": float(cv_mae.std()),

        "CV_RMSE": float(cv_rmse.mean()),

        "CV_R2": float(cv_r2.mean()),

        "R2_Gap": float(r2_gap),

        "MAE_Gap": float(mae_gap),

        "Training_Time_Seconds": float(elapsed),

        "Model_File": str(
            model_path.relative_to(BASE_DIR)
        )
    }

    results.append(result)

    print(
        f"Training MAE:     "
        f"{train_metrics['mae']:.4f}"
    )

    print(
        f"Training RMSE:    "
        f"{train_metrics['rmse']:.4f}"
    )

    print(
        f"Training R2:      "
        f"{train_metrics['r2']:.4f}"
    )

    print(
        f"Validation MAE:   "
        f"{val_metrics['mae']:.4f}"
    )

    print(
        f"Validation RMSE:  "
        f"{val_metrics['rmse']:.4f}"
    )

    print(
        f"Validation R2:    "
        f"{val_metrics['r2']:.4f}"
    )

    print(
        f"CV MAE:           "
        f"{cv_mae.mean():.4f}"
    )

    print(
        f"CV MAE STD:       "
        f"{cv_mae.std():.4f}"
    )

    print(
        f"R2 Gap:           "
        f"{r2_gap:.4f}"
    )

    print(
        f"MAE Gap:          "
        f"{mae_gap:.4f}"
    )

    print(
        f"Time:             "
        f"{elapsed:.2f} seconds"
    )

    print("Model saved:", model_path)

# ==========================================
# 10. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

baseline_mae = float(
    results_df.loc[
        results_df["Model"] == "Median Baseline",
        "Validation_MAE"
    ].iloc[0]
)

results_df["Baseline_Improvement_Pct"] = (
    (
        baseline_mae
        - results_df["Validation_MAE"]
    )
    / baseline_mae
) * 100

results_df = results_df.sort_values(
    by=[
        "Validation_MAE",
        "Validation_RMSE"
    ],
    ascending=True
).reset_index(drop=True)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

display_columns = [
    "Model",
    "Train_MAE",
    "Validation_MAE",
    "Validation_RMSE",
    "Train_R2",
    "Validation_R2",
    "CV_MAE",
    "R2_Gap",
    "Baseline_Improvement_Pct"
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 11. SELECT TOP 3 ML CANDIDATES
# ==========================================

ml_results = results_df[
    results_df["Model"] != "Median Baseline"
].copy()

top_three = ml_results.head(3)

best_candidate = top_three.iloc[0]

print("\n" + "=" * 75)
print("TOP 3 MODELS FOR HYPERPARAMETER TUNING")
print("=" * 75)

print(
    top_three[[
        "Model",
        "Validation_MAE",
        "Validation_RMSE",
        "Validation_R2",
        "CV_MAE",
        "R2_Gap"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\nCURRENT BEST CANDIDATE")

print("Model:", best_candidate["Model"])

print(
    "Validation MAE:",
    round(
        best_candidate["Validation_MAE"],
        4
    )
)

print(
    "Validation RMSE:",
    round(
        best_candidate["Validation_RMSE"],
        4
    )
)

print(
    "Validation R2:",
    round(
        best_candidate["Validation_R2"],
        4
    )
)

print(
    "Baseline improvement:",
    round(
        best_candidate[
            "Baseline_Improvement_Pct"
        ],
        2
    ),
    "%"
)

# ==========================================
# 12. SAVE COMPARISON REPORT
# ==========================================

comparison_path = (
    REPORT_DIR
    / "initial_model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

top_three.to_csv(
    REPORT_DIR / "top_three_models.csv",
    index=False
)

report = {
    "project": "Food Delivery Time Prediction",

    "version": "3.0",

    "dataset_type": "Synthetic",

    "random_seed": SEED,

    "training_records": len(X_train),

    "validation_records": len(X_val),

    "test_records_reserved": 1500,

    "test_used": False,

    "input_features": FEATURES,

    "cross_validation_folds": 5,

    "selection_metric": "Validation MAE",

    "baseline_validation_mae": baseline_mae,

    "best_initial_candidate": (
        best_candidate["Model"]
    ),

    "top_three_models": (
        top_three.to_dict(
            orient="records"
        )
    ),

    "model_comparison": (
        results_df.to_dict(
            orient="records"
        )
    ),

    "status": "Initial comparison completed",

    "limitations": [
        "Synthetic dataset evaluation only.",
        "Initial candidate is not the final model.",
        "Test data was not loaded during training.",
        "Real-world accuracy has not been established."
    ]
}

report_path = (
    REPORT_DIR
    / "initial_training_report.json"
)

with open(
    report_path,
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
# 13. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 75)

print("INITIAL MODEL TRAINING COMPLETED")

print("=" * 75)

print("Models evaluated:", len(results_df))

print("Cross-validation folds: 5")

print("Training records:", len(X_train))

print("Validation records:", len(X_val))

print("Test dataset used: NO")

print(
    "Best initial candidate:",
    best_candidate["Model"]
)

print("Comparison report:", comparison_path)

print("Training report:", report_path)

print("Candidate models:", MODEL_DIR)

print("\nNext phase: Hyperparameter tuning")

print("=" * 75)
