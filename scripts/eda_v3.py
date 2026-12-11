
from pathlib import Path
import json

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

DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

REPORT_DIR = BASE_DIR / "reports" / "v3"

GRAPH_DIR = REPORT_DIR / "eda"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "delivery_time_min"

sns.set_theme(
    style="whitegrid",
    palette="viridis"
)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 12
})

# ==========================================
# 2. LOAD TRAINING DATA ONLY
# ==========================================

df = pd.read_csv(
    DATA_DIR / "food_delivery_train.csv"
)

assert len(df) == 7000

assert df.isnull().sum().sum() == 0

generated_graphs = []

print("=" * 65)
print("FOOD DELIVERY V3.0 - EDA")
print("=" * 65)

print("Training records:", len(df))
print("Columns:", len(df.columns))
print("Dataset type: Synthetic")
print("Validation and test data excluded from EDA")


# ==========================================
# 3. GRAPH SAVING FUNCTION
# ==========================================

def save_graph(filename, title):

    plt.title(
        title,
        fontweight="bold",
        pad=15
    )

    plt.tight_layout()

    path = GRAPH_DIR / filename

    plt.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    generated_graphs.append({
        "filename": filename,
        "title": title
    })

    print("[SAVED]", filename)


# ==========================================
# 4. DELIVERY TIME DISTRIBUTION
# ==========================================

plt.figure()

sns.histplot(
    data=df,
    x=TARGET,
    bins=45,
    kde=True,
    color="#0d9488"
)

plt.axvline(
    df[TARGET].mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.axvline(
    df[TARGET].median(),
    color="orange",
    linestyle="--",
    label="Median"
)

plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Number of Orders")
plt.legend()

save_graph(
    "01_delivery_time_distribution.png",
    "Training Delivery Time Distribution"
)


# ==========================================
# 5. DELIVERY TIME BOXPLOT
# ==========================================

plt.figure(figsize=(11, 4))

sns.boxplot(
    data=df,
    x=TARGET,
    color="#14b8a6"
)

plt.xlabel("Delivery Time (Minutes)")

save_graph(
    "02_delivery_time_boxplot.png",
    "Delivery Time and Potential Outliers"
)


# ==========================================
# 6. CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(
    include=np.number
).drop(
    columns=["order_id"],
    errors="ignore"
)

correlation = numeric_df.corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

save_graph(
    "03_correlation_heatmap.png",
    "Numerical Feature Correlation"
)


# ==========================================
# 7. DISTANCE VS DELIVERY TIME
# ==========================================

plt.figure(figsize=(11, 7))

sns.scatterplot(
    data=df,
    x="distance_km",
    y=TARGET,
    hue="vehicle_type",
    alpha=0.35,
    s=20
)

plt.xlabel("Distance (KM)")
plt.ylabel("Delivery Time (Minutes)")

save_graph(
    "04_distance_vs_delivery_time.png",
    "Distance vs Delivery Time"
)


# ==========================================
# 8. TRAFFIC ANALYSIS
# ==========================================

plt.figure()

sns.boxplot(
    data=df,
    x="traffic_level",
    y=TARGET,
    order=["Low", "Medium", "High", "Jam"],
    hue="traffic_level",
    legend=False
)

plt.xlabel("Traffic Level")
plt.ylabel("Delivery Time (Minutes)")

save_graph(
    "05_traffic_vs_delivery_time.png",
    "Traffic Impact on Delivery Time"
)


# ==========================================
# 9. WEATHER ANALYSIS
# ==========================================

plt.figure()

sns.boxplot(
    data=df,
    x="weather",
    y=TARGET,
    order=["Clear", "Cloudy", "Rainy", "Foggy"],
    hue="weather",
    legend=False
)

plt.xlabel("Weather Condition")
plt.ylabel("Delivery Time (Minutes)")

save_graph(
    "06_weather_vs_delivery_time.png",
    "Weather Impact on Delivery Time"
)


# ==========================================
# 10. VEHICLE ANALYSIS
# ==========================================

plt.figure()

sns.boxplot(
    data=df,
    x="vehicle_type",
    y=TARGET,
    order=["Motorcycle", "Scooter", "Bicycle"],
    hue="vehicle_type",
    legend=False
)

plt.xlabel("Vehicle Type")
plt.ylabel("Delivery Time (Minutes)")

save_graph(
    "07_vehicle_vs_delivery_time.png",
    "Vehicle Type vs Delivery Time"
)


# ==========================================
# 11. PREPARATION TIME ANALYSIS
# ==========================================

plt.figure()

sns.regplot(
    data=df,
    x="restaurant_preparation_time_min",
    y=TARGET,
    scatter_kws={
        "alpha": 0.15,
        "s": 15
    },
    line_kws={
        "color": "red"
    }
)

plt.xlabel("Preparation Time (Minutes)")
plt.ylabel("Delivery Time (Minutes)")

save_graph(
    "08_preparation_vs_delivery_time.png",
    "Restaurant Preparation vs Delivery Time"
)


# ==========================================
# 12. ORDER HOUR ANALYSIS
# ==========================================

hourly = df.groupby(
    "order_hour"
)[TARGET].mean()

plt.figure()

plt.plot(
    hourly.index,
    hourly.values,
    marker="o",
    linewidth=2.5,
    color="#0d9488"
)

plt.xticks(range(8, 23))

plt.xlabel("Order Hour")
plt.ylabel("Average Delivery Time (Minutes)")

save_graph(
    "09_order_hour_analysis.png",
    "Average Delivery Time by Order Hour"
)


# ==========================================
# 13. BINARY FEATURE ANALYSIS
# ==========================================

def binary_analysis(column, filename, title):

    summary = df.groupby(
        column
    )[TARGET].mean().reindex(
        ["No", "Yes"]
    )

    plt.figure(figsize=(8, 6))

    ax = sns.barplot(
        x=summary.index,
        y=summary.values,
        hue=summary.index,
        legend=False,
        palette=["#0d9488", "#f59e0b"]
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            padding=5
        )

    plt.ylim(
        0,
        summary.max() * 1.20
    )

    plt.xlabel(
        column.replace("_", " ").title()
    )

    plt.ylabel(
        "Average Delivery Time (Minutes)"
    )

    save_graph(filename, title)


binary_analysis(
    "is_weekend",
    "10_weekend_analysis.png",
    "Weekend vs Weekday Delivery Time"
)

binary_analysis(
    "is_festival",
    "11_festival_analysis.png",
    "Festival Impact on Delivery Time"
)

binary_analysis(
    "multiple_deliveries",
    "12_multiple_deliveries_analysis.png",
    "Multiple Deliveries Impact"
)


# ==========================================
# 14. GROUP-WISE STATISTICAL ANALYSIS
# ==========================================

group_features = [
    "traffic_level",
    "weather",
    "vehicle_type",
    "is_weekend",
    "is_festival",
    "multiple_deliveries",
    "order_hour"
]

group_results = {}

for feature in group_features:

    print("\n" + "=" * 65)

    print(
        feature.replace("_", " ").upper()
    )

    summary = df.groupby(feature)[TARGET].agg(
        ["count", "mean", "median", "std"]
    ).round(3)

    print(summary.to_string())

    group_results[feature] = (
        summary.reset_index()
        .to_dict(orient="records")
    )

    summary.to_csv(
        REPORT_DIR / f"{feature}_summary.csv"
    )


# ==========================================
# 15. CORRELATION WITH TARGET
# ==========================================

target_correlation = correlation[
    TARGET
].drop(TARGET)

target_correlation = (
    target_correlation.sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )
)

print("\n" + "=" * 65)

print("NUMERICAL CORRELATION WITH TARGET")

print(
    target_correlation.round(4).to_string()
)


# ==========================================
# 16. TRAINING OUTLIER SUMMARY
# ==========================================

q1 = df[TARGET].quantile(0.25)

q3 = df[TARGET].quantile(0.75)

iqr = q3 - q1

lower = q1 - 1.5 * iqr

upper = q3 + 1.5 * iqr

outliers = df[
    (df[TARGET] < lower)
    | (df[TARGET] > upper)
]

print("\nOUTLIER SUMMARY")

print("Lower bound:", round(lower, 2))
print("Upper bound:", round(upper, 2))
print("Potential outliers:", len(outliers))
print("Outliers removed: 0")


# ==========================================
# 17. SAVE EDA METADATA
# ==========================================

report = {
    "project": "Food Delivery Time Prediction",
    "version": "3.0",
    "dataset_type": "Synthetic",
    "dataset_used": "Training only",
    "records": len(df),
    "input_features": 11,
    "target": TARGET,
    "target_statistics": {
        key: float(value)
        for key, value in
        df[TARGET].describe().items()
    },
    "target_correlations": {
        key: float(value)
        for key, value in
        target_correlation.items()
    },
    "potential_outliers": len(outliers),
    "outliers_removed": 0,
    "group_analysis": group_results,
    "total_graphs": len(generated_graphs),
    "graphs": generated_graphs,
    "limitations": [
        "Data is generated using a Python simulation.",
        "Relationships reflect simulation assumptions.",
        "Correlation does not establish causation.",
        "Real-world delivery behavior is not validated."
    ]
}

with open(
    REPORT_DIR / "eda_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

correlation.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)

# ==========================================
# 18. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 65)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Training records:", len(df))

print(
    "Total graphs generated:",
    len(generated_graphs)
)

print("Outliers removed: 0")

print("Graph location:", GRAPH_DIR)

print(
    "EDA report:",
    REPORT_DIR / "eda_summary.json"
)

print("=" * 65)
