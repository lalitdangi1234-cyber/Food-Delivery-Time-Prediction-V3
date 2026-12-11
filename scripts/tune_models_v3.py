
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV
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
N_ITER = 20

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

REPORT_DIR = BASE_DIR / "reports" / "v3"

MODEL_DIR = BASE_DIR / "models" / "v3_candidates"

TUNED_DIR = MODEL_DIR / "tuned"

TUNED_DIR.mkdir(parents=True, exist_ok=True)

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

print("=" * 75)
print("FOOD DELIVERY V3.0 - HYPERPARAMETER TUNING")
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

assert set(train["order_id"]).isdisjoint(
    validation["order_id"]
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Test dataset: NOT LOADED")

# ==========================================
# 3. CROSS-VALIDATION CONFIGURATION
# ==========================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

# ==========================================
# 4. HYPERPARAMETER SEARCH SPACES
# ==========================================

configurations = {

    "HistGradientBoosting": {

        "file": "histgradientboosting.pkl",

        "params": {

            "model__max_iter": [
                150, 200, 300, 400, 500
            ],

            "model__learning_rate": [
                0.02, 0.03, 0.05, 0.07, 0.1
            ],

            "model__max_leaf_nodes": [
                15, 23, 31, 45, 63
            ],

            "model__max_depth": [
                None, 4, 6, 8, 10
            ],

            "model__min_samples_leaf": [
                10, 15, 20, 30, 40
            ],

            "model__l2_regularization": [
                0.0, 0.1, 0.5, 1.0, 2.0, 5.0
            ]
        }
    },

    "Gradient Boosting": {

        "file": "gradient_boosting.pkl",

        "params": {

            "model__n_estimators": [
                150, 200, 300, 400, 500
            ],

            "model__learning_rate": [
                0.02, 0.03, 0.05, 0.07, 0.1
            ],

            "model__max_depth": [
                2, 3, 4, 5
            ],

            "model__min_samples_split": [
                2, 5, 10, 15
            ],

            "model__min_samples_leaf": [
                3, 5, 8, 10, 15
            ],

            "model__subsample": [
                0.7, 0.8, 0.9, 1.0
            ],

            "model__max_features": [
                None, 0.7, 0.9, 1.0
            ]
        }
    },

    "Extra Trees": {

        "file": "extra_trees.pkl",

        "params": {

            "model__n_estimators": [
                150, 200, 300, 400
            ],

            "model__max_depth": [
                10, 15, 20, 25, None
            ],

            "model__min_samples_split": [
                2, 5, 10, 15
            ],

            "model__min_samples_leaf": [
                1, 2, 3, 5, 8
            ],

            "model__max_features": [
                0.5, 0.7, 0.9, 1.0
            ]
        }
    }
}

# ==========================================
# 5. MODEL EVALUATION FUNCTION
# ==========================================

def evaluate(y_true, y_pred):

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        )
    }


def evaluate_pipeline(pipeline):

    train_pred = pipeline.predict(X_train)

    val_pred = pipeline.predict(X_val)

    assert np.isfinite(train_pred).all()
    assert np.isfinite(val_pred).all()

    train_metrics = evaluate(
        y_train, train_pred
    )

    val_metrics = evaluate(
        y_val, val_pred
    )

    return train_metrics, val_metrics


# ==========================================
# 6. LOAD INITIAL MODEL RESULTS
# ==========================================

initial_results = pd.read_csv(
    REPORT_DIR / "initial_model_comparison.csv"
)

baseline_mae = float(
    initial_results.loc[
        initial_results["Model"] == "Median Baseline",
        "Validation_MAE"
    ].iloc[0]
)

tuning_results = []

all_candidates = []

search_reports = {}

# ==========================================
# 7. TUNE TOP THREE MODELS
# ==========================================

for index, (name, config) in enumerate(
    configurations.items(),
    start=1
):

    print("\n" + "=" * 75)

    print(
        f"TUNING MODEL {index}/3: {name}"
    )

    print("=" * 75)

    start_time = time.perf_counter()

    original_path = MODEL_DIR / config["file"]

    # Load only our locally generated model.

    original_pipeline = joblib.load(
        original_path
    )

    assert list(
        original_pipeline.feature_names_in_
    ) == FEATURES

    # Clone removes fitted state.
    # Preprocessing is fitted inside each CV fold.

    pipeline = clone(original_pipeline)

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=config["params"],

        n_iter=N_ITER,

        scoring="neg_mean_absolute_error",

        cv=cv,

        random_state=SEED,

        n_jobs=1,

        verbose=1,

        refit=True,

        return_train_score=True,

        error_score="raise"
    )

    # Hyperparameter search uses training only.

    search.fit(
        X_train,
        y_train
    )

    tuned_pipeline = search.best_estimator_

    best_cv_mae = float(
        -search.best_score_
    )

    train_metrics, val_metrics = (
        evaluate_pipeline(tuned_pipeline)
    )

    initial_row = initial_results.loc[
        initial_results["Model"] == name
    ].iloc[0]

    initial_mae = float(
        initial_row["Validation_MAE"]
    )

    improvement_pct = (
        (initial_mae - val_metrics["mae"])
        / initial_mae
    ) * 100

    r2_gap = (
        train_metrics["r2"]
        - val_metrics["r2"]
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    tuned_path = TUNED_DIR / (
        "tuned_" + config["file"]
    )

    joblib.dump(
        tuned_pipeline,
        tuned_path,
        compress=3
    )

    result = {

        "Model": name,

        "Initial_Validation_MAE": initial_mae,

        "Train_MAE": train_metrics["mae"],

        "Train_RMSE": train_metrics["rmse"],

        "Train_R2": train_metrics["r2"],

        "Validation_MAE": val_metrics["mae"],

        "Validation_RMSE": val_metrics["rmse"],

        "Validation_R2": val_metrics["r2"],

        "CV_MAE": best_cv_mae,

        "CV_MAE_STD": float(
            search.cv_results_[
                "std_test_score"
            ][search.best_index_]
        ),

        "R2_Gap": float(r2_gap),

        "MAE_Gap": float(
            val_metrics["mae"]
            - train_metrics["mae"]
        ),

        "Tuning_Improvement_Pct": float(
            improvement_pct
        ),

        "Baseline_Improvement_Pct": float(
            (
                baseline_mae
                - val_metrics["mae"]
            ) / baseline_mae * 100
        ),

        "Tuning_Time_Seconds": float(elapsed),

        "Model_File": str(
            tuned_path.relative_to(BASE_DIR)
        )
    }

    tuning_results.append(result)

    # Keep both initial and tuned models
    # eligible for final selection.

    all_candidates.append({

        "Model": name,

        "Variant": "Initial",

        "Validation_MAE": initial_mae,

        "Validation_RMSE": float(
            initial_row["Validation_RMSE"]
        ),

        "Validation_R2": float(
            initial_row["Validation_R2"]
        ),

        "Train_MAE": float(
            initial_row["Train_MAE"]
        ),

        "Train_R2": float(
            initial_row["Train_R2"]
        ),

        "CV_MAE": float(
            initial_row["CV_MAE"]
        ),

        "R2_Gap": float(
            initial_row["R2_Gap"]
        ),

        "Model_File": str(
            original_path.relative_to(BASE_DIR)
        )
    })

    all_candidates.append({

        "Model": name,

        "Variant": "Tuned",

        "Validation_MAE": val_metrics["mae"],

        "Validation_RMSE": val_metrics["rmse"],

        "Validation_R2": val_metrics["r2"],

        "Train_MAE": train_metrics["mae"],

        "Train_R2": train_metrics["r2"],

        "CV_MAE": best_cv_mae,

        "R2_Gap": float(r2_gap),

        "Model_File": str(
            tuned_path.relative_to(BASE_DIR)
        )
    })

    # Save complete search results.

    search_filename = (
        name.lower().replace(" ", "_")
        + "_cv_results.csv"
    )

    pd.DataFrame(
        search.cv_results_
    ).to_csv(
        REPORT_DIR / search_filename,
        index=False
    )

    search_reports[name] = {

        "best_parameters": search.best_params_,

        "best_cv_mae": best_cv_mae,

        "initial_validation_mae": initial_mae,

        "tuned_validation_mae": val_metrics["mae"],

        "validation_improvement_pct": float(
            improvement_pct
        )
    }

    print("\nBEST HYPERPARAMETERS")

    for parameter, value in (
        search.best_params_.items()
    ):

        print(
            parameter.replace("model__", ""),
            ":",
            value
        )

    print("\nMODEL PERFORMANCE")

    print(
        f"Initial Validation MAE: {initial_mae:.4f}"
    )

    print(
        f"Tuned Validation MAE:   {val_metrics['mae']:.4f}"
    )

    print(
        f"Tuned Validation RMSE:  {val_metrics['rmse']:.4f}"
    )

    print(
        f"Tuned Validation R2:    {val_metrics['r2']:.4f}"
    )

    print(
        f"Training R2:            {train_metrics['r2']:.4f}"
    )

    print(
        f"Best CV MAE:            {best_cv_mae:.4f}"
    )

    print(
        f"R2 Gap:                 {r2_gap:.4f}"
    )

    print(
        f"Tuning Improvement:     {improvement_pct:.2f}%"
    )

    print(
        f"Tuning Time:            {elapsed:.2f} seconds"
    )

    print("Saved model:", tuned_path)

# ==========================================
# 8. TUNED MODEL COMPARISON
# ==========================================

tuning_df = pd.DataFrame(
    tuning_results
).sort_values(
    ["Validation_MAE", "Validation_RMSE"]
)

tuning_df.to_csv(
    REPORT_DIR / "tuned_model_comparison.csv",
    index=False
)

print("\n" + "=" * 75)

print("TUNED MODEL COMPARISON")

print("=" * 75)

print(
    tuning_df[[
        "Model",
        "Initial_Validation_MAE",
        "Validation_MAE",
        "Validation_R2",
        "CV_MAE",
        "R2_Gap",
        "Tuning_Improvement_Pct"
    ]].round(4).to_string(index=False)
)

# ==========================================
# 9. INITIAL VS TUNED MODEL SELECTION
# ==========================================

selection_df = pd.DataFrame(
    all_candidates
).sort_values(
    by=[
        "Validation_MAE",
        "Validation_RMSE"
    ]
).reset_index(drop=True)

selection_df.to_csv(
    REPORT_DIR / "final_candidate_comparison.csv",
    index=False
)

print("\n" + "=" * 75)

print("INITIAL VS TUNED MODEL COMPARISON")

print("=" * 75)

print(
    selection_df[[
        "Model",
        "Variant",
        "Validation_MAE",
        "Validation_RMSE",
        "Validation_R2",
        "CV_MAE",
        "R2_Gap"
    ]].round(4).to_string(index=False)
)

# ==========================================
# 10. SELECT FINAL CANDIDATE
# ==========================================

winner = selection_df.iloc[0].to_dict()

winner_path = BASE_DIR / winner["Model_File"]

selected_pipeline = joblib.load(
    winner_path
)

selected_path = (
    MODEL_DIR / "selected_v3_candidate.pkl"
)

joblib.dump(
    selected_pipeline,
    selected_path,
    compress=3
)

selected_parameters = (
    selected_pipeline.named_steps["model"]
    .get_params()
)

# ==========================================
# 11. SAVE SELECTION REPORT
# ==========================================

report = {

    "project": "Food Delivery Time Prediction",

    "version": "3.0",

    "dataset_type": "Synthetic",

    "random_seed": SEED,

    "training_records": len(X_train),

    "validation_records": len(X_val),

    "test_records_reserved": 1500,

    "test_used": False,

    "cross_validation_folds": 5,

    "search_iterations_per_model": N_ITER,

    "selection_metric": "Validation MAE",

    "selected_candidate": winner,

    "selected_hyperparameters": selected_parameters,

    "selected_model_path": str(
        selected_path.relative_to(BASE_DIR)
    ),

    "tuning_results": search_reports,

    "all_candidates": selection_df.to_dict(
        orient="records"
    ),

    "status": (
        "Candidate selected before final test evaluation"
    ),

    "limitations": [
        "Evaluation uses synthetic data.",
        "Validation data was used for model selection.",
        "Final test evaluation is still pending.",
        "Real-world accuracy has not been established."
    ]
}

report_path = (
    REPORT_DIR / "model_selection_v3.json"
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
# 12. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 75)

print("HYPERPARAMETER TUNING COMPLETED")

print("=" * 75)

print("Selected model:", winner["Model"])

print("Selected variant:", winner["Variant"])

print(
    "Validation MAE:",
    round(winner["Validation_MAE"], 4)
)

print(
    "Validation RMSE:",
    round(winner["Validation_RMSE"], 4)
)

print(
    "Validation R2:",
    round(winner["Validation_R2"], 4)
)

print(
    "CV MAE:",
    round(winner["CV_MAE"], 4)
)

print(
    "R2 Gap:",
    round(winner["R2_Gap"], 4)
)

print("Test dataset used: NO")

print("Selected candidate:", selected_path)

print("Selection report:", report_path)

print("\nNext phase: Final model evaluation")

print("=" * 75)
