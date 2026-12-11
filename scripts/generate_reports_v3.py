
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports" / "v3"

OUTPUT_DIR = REPORT_DIR / "evaluation"

PUBLIC_DIR = (
    BASE_DIR
    / "frontend"
    / "public"
    / "reports_v3"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.figsize": (11, 6),
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "axes.titleweight": "bold",
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "font.family": "DejaVu Sans"
})

GREEN = "#059669"
BLUE = "#2563eb"
ORANGE = "#ea580c"
GRAY = "#94a3b8"
RED = "#dc2626"

graphs = []

print("=" * 70)
print("FOOD DELIVERY V3.0 - MODEL EVALUATION GRAPHS")
print("=" * 70)

# ==========================================
# 2. LOAD EXISTING EVALUATION REPORTS
# ==========================================

with open(
    REPORT_DIR / "final_evaluation_v3.json",
    encoding="utf-8"
) as file:

    report = json.load(file)

predictions = pd.read_csv(
    REPORT_DIR / "final_test_predictions.csv"
)

initial = pd.read_csv(
    REPORT_DIR / "initial_model_comparison.csv"
)

tuned = pd.read_csv(
    REPORT_DIR / "tuned_model_comparison.csv"
)

importance = pd.read_csv(
    REPORT_DIR / "final_feature_importance.csv"
)

extreme = pd.read_csv(
    REPORT_DIR / "extreme_delivery_errors.csv"
)

assert len(predictions) == 1500

actual = predictions["actual_delivery_time"]

predicted = predictions["predicted_delivery_time"]

residual = predictions["residual"]

absolute_error = predictions["absolute_error"]

dev = report["development_metrics"]

test = report["test_metrics"]

baseline = report["baseline_metrics"]

# ==========================================
# 3. GRAPH SAVING FUNCTION
# ==========================================

def save_graph(filename, title):

    path = OUTPUT_DIR / filename

    plt.figtext(
        0.5,
        0.012,
        "Food Delivery Time Prediction V3.0 | Synthetic Dataset",
        ha="center",
        fontsize=9,
        color="#64748b"
    )

    plt.tight_layout(
        rect=[0, 0.035, 1, 1]
    )

    plt.savefig(
        path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    shutil.copy2(
        path,
        PUBLIC_DIR / filename
    )

    graphs.append({
        "filename": filename,
        "title": title,
        "category": "Model Evaluation"
    })

    print("[SAVED]", filename)


def add_bar_labels(ax, decimals=2):

    for container in ax.containers:

        if isinstance(
            container,
            matplotlib.container.BarContainer
        ):

            ax.bar_label(
                container,
                fmt=f"%.{decimals}f",
                padding=4,
                fontsize=9
            )


# ==========================================
# 4. INITIAL MODEL COMPARISON
# ==========================================

data = initial.sort_values(
    "Validation_MAE",
    ascending=False
)

fig, ax = plt.subplots(figsize=(11, 7))

colors = [
    GRAY if name == "Median Baseline"
    else GREEN
    for name in data["Model"]
]

ax.barh(
    data["Model"],
    data["Validation_MAE"],
    color=colors
)

ax.set_title("Initial Model Comparison")

ax.set_xlabel("Validation MAE (minutes)")

ax.set_xlim(
    0,
    data["Validation_MAE"].max() * 1.18
)

add_bar_labels(ax)

save_graph(
    "01_initial_model_comparison.png",
    "Initial Model Comparison"
)

# ==========================================
# 5. HYPERPARAMETER TUNING COMPARISON
# ==========================================

x = np.arange(len(tuned))

width = 0.35

fig, ax = plt.subplots()

ax.bar(
    x - width / 2,
    tuned["Initial_Validation_MAE"],
    width,
    label="Before Tuning",
    color=GRAY
)

ax.bar(
    x + width / 2,
    tuned["Validation_MAE"],
    width,
    label="After Tuning",
    color=GREEN
)

ax.set_xticks(x)

ax.set_xticklabels(tuned["Model"])

ax.set_ylabel("Validation MAE (minutes)")

ax.set_title("Hyperparameter Tuning Improvement")

ax.legend()

ax.set_ylim(
    0,
    tuned["Initial_Validation_MAE"].max() * 1.25
)

add_bar_labels(ax)

save_graph(
    "02_hyperparameter_tuning.png",
    "Hyperparameter Tuning Improvement"
)

# ==========================================
# 6. ACTUAL VS PREDICTED
# ==========================================

fig, ax = plt.subplots(figsize=(8, 8))

ax.scatter(
    actual,
    predicted,
    alpha=0.45,
    s=20,
    color=GREEN
)

minimum = min(
    actual.min(),
    predicted.min()
)

maximum = max(
    actual.max(),
    predicted.max()
)

ax.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    color=RED,
    label="Perfect Prediction"
)

ax.set_xlabel("Actual Delivery Time (minutes)")

ax.set_ylabel("Predicted Delivery Time (minutes)")

ax.set_title("Actual vs Predicted Delivery Time")

ax.set_aspect("equal", adjustable="box")

ax.legend()

ax.text(
    0.04,
    0.94,
    f"Test R2 = {test['r2']:.4f}",
    transform=ax.transAxes,
    fontsize=12,
    bbox={
        "facecolor": "white",
        "alpha": 0.9
    }
)

save_graph(
    "03_actual_vs_predicted.png",
    "Actual vs Predicted"
)

# ==========================================
# 7. RESIDUAL ANALYSIS
# ==========================================

fig, ax = plt.subplots()

ax.scatter(
    predicted,
    residual,
    alpha=0.45,
    s=20,
    color=BLUE
)

ax.axhline(
    0,
    color=RED,
    linestyle="--"
)

ax.set_xlabel("Predicted Delivery Time (minutes)")

ax.set_ylabel("Residual: Actual - Predicted")

ax.set_title("Residual Analysis")

save_graph(
    "04_residual_analysis.png",
    "Residual Analysis"
)

# ==========================================
# 8. RESIDUAL DISTRIBUTION
# ==========================================

fig, ax = plt.subplots()

sns.histplot(
    residual,
    bins=35,
    kde=True,
    color=GREEN,
    ax=ax
)

ax.axvline(
    0,
    color=RED,
    linestyle="--",
    label="Zero Error"
)

ax.axvline(
    residual.mean(),
    color=BLUE,
    linestyle=":",
    label="Mean Residual"
)

ax.set_xlabel("Residual (minutes)")

ax.set_title("Residual Distribution")

ax.legend()

save_graph(
    "05_residual_distribution.png",
    "Residual Distribution"
)

# ==========================================
# 9. ABSOLUTE ERROR DISTRIBUTION
# ==========================================

fig, ax = plt.subplots()

sns.histplot(
    absolute_error,
    bins=35,
    color=BLUE,
    ax=ax
)

for value, color in [
    (5, GREEN),
    (10, ORANGE),
    (15, RED)
]:

    ax.axvline(
        value,
        color=color,
        linestyle="--",
        label=f"{value} Minutes"
    )

ax.set_xlabel("Absolute Error (minutes)")

ax.set_title("Absolute Prediction Error Distribution")

ax.legend()

save_graph(
    "06_absolute_error_distribution.png",
    "Absolute Error Distribution"
)

# ==========================================
# 10. PREDICTION ERROR TOLERANCE
# ==========================================

thresholds = [5, 10, 15]

percentages = [
    float((absolute_error <= value).mean() * 100)
    for value in thresholds
]

fig, ax = plt.subplots()

ax.bar(
    ["Within 5 min", "Within 10 min", "Within 15 min"],
    percentages,
    color=[BLUE, GREEN, "#047857"]
)

ax.set_ylim(0, 110)

ax.set_ylabel("Predictions (%)")

ax.set_title("Prediction Error Tolerance")

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=5
    )

save_graph(
    "07_prediction_error_tolerance.png",
    "Prediction Error Tolerance"
)

# ==========================================
# 11. PERMUTATION FEATURE IMPORTANCE
# ==========================================

data = importance.sort_values(
    "Importance",
    ascending=True
)

labels = (
    data["Feature"]
    .str.replace("_", " ")
    .str.title()
)

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    labels,
    data["Importance"],
    xerr=data["Importance_STD"],
    color=GREEN,
    capsize=3
)

ax.axvline(
    0,
    color="#334155",
    linewidth=1
)

ax.set_xlabel(
    "Increase in MAE after feature shuffling (minutes)"
)

ax.set_title("Permutation Feature Importance")

save_graph(
    "08_feature_importance.png",
    "Permutation Feature Importance"
)

# ==========================================
# 12. OVERFITTING ANALYSIS
# ==========================================

fig, ax = plt.subplots()

scores = [
    dev["r2"],
    test["r2"]
]

ax.bar(
    ["Development R2", "Final Test R2"],
    scores,
    color=[BLUE, GREEN],
    width=0.5
)

ax.set_ylim(0, 1.12)

ax.set_ylabel("R2 Score")

ax.set_title(
    "Generalization and Overfitting Analysis"
)

add_bar_labels(ax, decimals=4)

ax.text(
    0.5,
    0.07,
    f"R2 Gap = {report['r2_gap']:.4f}",
    transform=ax.transAxes,
    ha="center",
    fontsize=13
)

save_graph(
    "09_overfitting_analysis.png",
    "Overfitting Analysis"
)

# ==========================================
# 13. BASELINE COMPARISON
# ==========================================

fig, ax = plt.subplots()

ax.bar(
    ["Median Baseline", "Tuned Gradient Boosting"],
    [baseline["mae"], test["mae"]],
    color=[GRAY, GREEN],
    width=0.55
)

ax.set_ylabel("Test MAE (minutes)")

ax.set_ylim(
    0,
    baseline["mae"] * 1.25
)

ax.set_title(
    "Baseline vs Final Model - "
    f"{report['baseline_improvement_pct']:.2f}% MAE Reduction"
)

add_bar_labels(ax, decimals=4)

save_graph(
    "10_baseline_improvement.png",
    "Baseline Improvement"
)

# ==========================================
# 14. TRAFFIC, WEATHER AND VEHICLE ERRORS
# ==========================================

group_configs = [

    (
        "traffic_level",
        "11_error_by_traffic.png",
        "Prediction Error by Traffic Level"
    ),

    (
        "weather",
        "12_error_by_weather.png",
        "Prediction Error by Weather"
    ),

    (
        "vehicle_type",
        "13_error_by_vehicle.png",
        "Prediction Error by Vehicle Type"
    )
]

for feature, filename, title in group_configs:

    data = pd.read_csv(
        REPORT_DIR / f"test_error_by_{feature}.csv"
    )

    fig, ax = plt.subplots()

    ax.bar(
        data["Category"],
        data["MAE"],
        color=BLUE
    )

    ax.set_ylim(
        0,
        data["MAE"].max() * 1.25
    )

    ax.set_ylabel("Test MAE (minutes)")

    ax.set_title(title)

    for index, row in data.iterrows():

        ax.text(
            index,
            row["MAE"] + 0.12,
            f"{row['MAE']:.2f}\n(n={row['Records']})",
            ha="center",
            fontsize=10
        )

    save_graph(
        filename,
        title
    )

# ==========================================
# 15. EXTREME DELIVERY ERROR
# ==========================================

fig, ax = plt.subplots()

ax.bar(
    extreme["Group"],
    extreme["MAE"],
    color=[GREEN, ORANGE]
)

ax.set_ylabel("Test MAE (minutes)")

ax.set_title("Extreme Delivery Time Error Analysis")

ax.set_ylim(
    0,
    extreme["MAE"].max() * 1.3
)

for index, row in extreme.iterrows():

    ax.text(
        index,
        row["MAE"] + 0.15,
        f"{row['MAE']:.2f}\n(n={row['Records']})",
        ha="center"
    )

save_graph(
    "14_extreme_delivery_analysis.png",
    "Extreme Delivery Analysis"
)

# ==========================================
# 16. CUMULATIVE ERROR DISTRIBUTION
# ==========================================

sorted_errors = np.sort(
    absolute_error.to_numpy()
)

cumulative = (
    np.arange(1, len(sorted_errors) + 1)
    / len(sorted_errors)
    * 100
)

fig, ax = plt.subplots()

ax.plot(
    sorted_errors,
    cumulative,
    color=GREEN,
    linewidth=2.5
)

ax.axhline(
    90,
    color=ORANGE,
    linestyle="--",
    label="90% of Predictions"
)

ax.axvline(
    report["error_analysis"]["p90_absolute_error"],
    color=BLUE,
    linestyle="--",
    label="90th Percentile Error"
)

ax.set_xlabel("Absolute Error (minutes)")

ax.set_ylabel("Cumulative Predictions (%)")

ax.set_title("Cumulative Prediction Error Distribution")

ax.legend()

save_graph(
    "15_cumulative_error.png",
    "Cumulative Error Distribution"
)

# ==========================================
# 17. DATASET SPLIT VISUALIZATION
# ==========================================

fig, ax = plt.subplots(figsize=(9, 7))

ax.pie(
    [7000, 1500, 1500],
    labels=[
        "Training (7,000)",
        "Validation (1,500)",
        "Testing (1,500)"
    ],
    autopct="%1.0f%%",
    startangle=90,
    colors=[GREEN, BLUE, ORANGE],
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 2
    }
)

ax.set_title("Original Dataset Split - 10,000 Records")

save_graph(
    "16_dataset_split.png",
    "Dataset Split"
)

# ==========================================
# 18. COPY EXISTING EDA GRAPHS
# ==========================================

eda_dir = REPORT_DIR / "eda"

eda_files = sorted(
    eda_dir.glob("*.png")
)

assert len(eda_files) == 12

for path in eda_files:

    filename = "eda_" + path.name

    shutil.copy2(
        path,
        PUBLIC_DIR / filename
    )

    title = (
        path.stem[3:]
        .replace("_", " ")
        .title()
    )

    graphs.append({

        "filename": filename,

        "title": title,

        "category": "Exploratory Data Analysis"
    })

    print("[COPIED]", filename)

# ==========================================
# 19. CREATE FRONTEND REPORT JSON
# ==========================================

dashboard_report = {

    "project": report["project"],

    "version": "3.0",

    "dataset_type": "Synthetic",

    "selected_model": "Tuned Gradient Boosting Regressor",

    "dataset": {

        "total_records": 10000,

        "training_records": 7000,

        "validation_records": 1500,

        "final_training_records": 8500,

        "testing_records": 1500,

        "input_features": 11,

        "source": "Project-owned Python simulation",

        "random_seed": 42
    },

    "metrics": {

        "train_mae": dev["mae"],

        "train_rmse": dev["rmse"],

        "train_r2": dev["r2"],

        "test_mae": test["mae"],

        "test_rmse": test["rmse"],

        "test_r2": test["r2"],

        "test_mape_pct": test["mape_pct"],

        "r2_gap": report["r2_gap"],

        "baseline_mae": baseline["mae"],

        "baseline_rmse": baseline["rmse"],

        "baseline_r2": baseline["r2"],

        "baseline_improvement_pct":
            report["baseline_improvement_pct"]
    },

    "hyperparameters": report["hyperparameters"],

    "error_analysis": report["error_analysis"],

    "feature_importance": report["feature_importance"],

    "group_error_analysis": report["group_error_analysis"],

    "extreme_delivery_analysis":
        report["extreme_delivery_analysis"],

    "initial_model_comparison":
        initial.to_dict(orient="records"),

    "tuned_model_comparison":
        tuned.to_dict(orient="records"),

    "sample_prediction_min":
        report["sample_prediction_min"],

    "limitations": report["limitations"],

    "graphs": graphs
}

# Convert any missing comparison values to JSON null.

def clean_json(value):

    if isinstance(value, dict):

        return {
            key: clean_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            clean_json(item)
            for item in value
        ]

    if isinstance(value, (float, np.floating)):

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    if isinstance(value, np.integer):

        return int(value)

    return value


json_path = (
    PUBLIC_DIR / "model_evaluation.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        clean_json(dashboard_report),
        file,
        indent=4,
        allow_nan=False
    )

# ==========================================
# 20. FINAL VERIFICATION
# ==========================================

assert len(graphs) == 28

for graph in graphs:

    path = PUBLIC_DIR / graph["filename"]

    assert path.exists()

    assert path.stat().st_size > 0

with open(
    json_path,
    encoding="utf-8"
) as file:

    saved_report = json.load(file)

assert len(saved_report["graphs"]) == 28

print("\n" + "=" * 70)

print("MODEL REPORTS GENERATED SUCCESSFULLY")

print("=" * 70)

print("Evaluation graphs: 16")

print("EDA graphs: 12")

print("Total graphs:", len(graphs))

print("Model:", dashboard_report["selected_model"])

print("Test R2:", round(test["r2"], 4))

print("Test MAE:", round(test["mae"], 4))

print("Test RMSE:", round(test["rmse"], 4))

print("Evaluation folder:", OUTPUT_DIR)

print("Frontend reports:", PUBLIC_DIR)

print("Dashboard JSON:", json_path)

print("Graph verification: PASS")

print("\nNext phase: FastAPI Backend V3.0")

print("=" * 70)
