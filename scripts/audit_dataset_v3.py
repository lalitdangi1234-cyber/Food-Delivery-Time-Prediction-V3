
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

REPORT_DIR = BASE_DIR / "reports" / "v3"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

EXPECTED_COLUMNS = [
    "order_id",
    *FEATURES,
    TARGET
]

NUMERIC_RANGES = {
    "delivery_person_age": (18, 50),
    "delivery_person_rating": (2.5, 5.0),
    "distance_km": (0.5, 18.0),
    "restaurant_preparation_time_min": (5, 30),
    "order_hour": (8, 22)
}

CATEGORIES = {
    "traffic_level": {
        "Low", "Medium", "High", "Jam"
    },
    "weather": {
        "Clear", "Cloudy", "Rainy", "Foggy"
    },
    "vehicle_type": {
        "Motorcycle", "Scooter", "Bicycle"
    },
    "is_weekend": {"Yes", "No"},
    "is_festival": {"Yes", "No"},
    "multiple_deliveries": {"Yes", "No"}
}

# ==========================================
# 1. LOAD DATASETS
# ==========================================

train = pd.read_csv(
    DATA_DIR / "food_delivery_train.csv"
)

validation = pd.read_csv(
    DATA_DIR / "food_delivery_validation.csv"
)

test = pd.read_csv(
    DATA_DIR / "food_delivery_test.csv"
)

full = pd.read_csv(
    DATA_DIR / "food_delivery_full.csv"
)

datasets = {
    "Training": train,
    "Validation": validation,
    "Testing": test
}

checks = []

def check(name, condition):
    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


print("=" * 65)
print("FOOD DELIVERY V3.0 - DATA QUALITY AUDIT")
print("=" * 65)

# ==========================================
# 2. DATASET SIZE
# ==========================================

check("Full dataset: 10000 rows", len(full) == 10000)

check("Training: 7000 rows", len(train) == 7000)

check(
    "Validation: 1500 rows",
    len(validation) == 1500
)

check("Testing: 1500 rows", len(test) == 1500)

# ==========================================
# 3. SCHEMA AND DATA QUALITY
# ==========================================

for name, df in datasets.items():

    print(f"\n{name.upper()} DATASET")

    check(
        f"{name}: Correct columns",
        list(df.columns) == EXPECTED_COLUMNS
    )

    if not set(EXPECTED_COLUMNS).issubset(df.columns):
        raise ValueError(f"{name}: Missing required columns")

    check(
        f"{name}: No missing values",
        df.isnull().sum().sum() == 0
    )

    check(
        f"{name}: No duplicate order IDs",
        df["order_id"].is_unique
    )

    check(
        f"{name}: No duplicate rows",
        df.duplicated().sum() == 0
    )

    check(
        f"{name}: Positive finite target",
        np.isfinite(df[TARGET]).all()
        and (df[TARGET] > 0).all()
    )

    for column, limits in NUMERIC_RANGES.items():

        minimum, maximum = limits

        valid = (
            pd.api.types.is_numeric_dtype(df[column])
            and np.isfinite(df[column]).all()
            and df[column].between(
                minimum, maximum
            ).all()
        )

        check(
            f"{name}: Valid {column}",
            valid
        )

    for column, allowed in CATEGORIES.items():

        check(
            f"{name}: Valid {column}",
            df[column].isin(allowed).all()
        )

# ==========================================
# 4. SPLIT OVERLAP CHECKS
# ==========================================

print("\nSPLIT OVERLAP CHECKS")

train_ids = set(train["order_id"])
val_ids = set(validation["order_id"])
test_ids = set(test["order_id"])

check(
    "Train-validation ID overlap = 0",
    train_ids.isdisjoint(val_ids)
)

check(
    "Train-test ID overlap = 0",
    train_ids.isdisjoint(test_ids)
)

check(
    "Validation-test ID overlap = 0",
    val_ids.isdisjoint(test_ids)
)

check(
    "All split IDs match full dataset",
    train_ids | val_ids | test_ids
    == set(full["order_id"])
)

combined = pd.concat(
    [train, validation, test],
    ignore_index=True
)

check(
    "Split records match full dataset",
    combined.sort_values("order_id")
    .reset_index(drop=True)
    .equals(
        full.sort_values("order_id")
        .reset_index(drop=True)
    )
)

# ==========================================
# 5. IDENTICAL FEATURE COMBINATIONS
# ==========================================

def feature_overlap(left, right):

    left_features = left[FEATURES].drop_duplicates()

    right_features = right[FEATURES].drop_duplicates()

    matches = left_features.merge(
        right_features,
        on=FEATURES,
        how="inner"
    )

    return len(matches)


overlaps = {
    "train_validation": feature_overlap(
        train, validation
    ),
    "train_test": feature_overlap(
        train, test
    ),
    "validation_test": feature_overlap(
        validation, test
    )
}

for name, count in overlaps.items():

    check(
        f"{name}: Identical feature combinations = 0",
        count == 0
    )

# ==========================================
# 6. FEATURE LEAKAGE CHECKS
# ==========================================

print("\nFEATURE LEAKAGE CHECKS")

check(
    "Target excluded from input features",
    TARGET not in FEATURES
)

check(
    "Order ID excluded from input features",
    "order_id" not in FEATURES
)

check(
    "Exactly 11 input features",
    len(FEATURES) == 11
)

# ==========================================
# 7. TRAINING OUTLIER ANALYSIS
# ==========================================

print("\nTRAINING TARGET OUTLIER ANALYSIS")

q1 = train[TARGET].quantile(0.25)
q3 = train[TARGET].quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = train[
    (train[TARGET] < lower_bound)
    | (train[TARGET] > upper_bound)
]

outlier_percentage = (
    len(outliers) / len(train)
) * 100

print("Q1:", round(q1, 2))
print("Q3:", round(q3, 2))
print("IQR:", round(iqr, 2))

print(
    "Lower bound:",
    round(lower_bound, 2)
)

print(
    "Upper bound:",
    round(upper_bound, 2)
)

print("Potential outliers:", len(outliers))

print(
    "Outlier percentage:",
    round(outlier_percentage, 2)
)

print("\nTOP 10 LONGEST TRAINING DELIVERIES")

print(
    train.nlargest(10, TARGET)[[
        "distance_km",
        "traffic_level",
        "weather",
        "vehicle_type",
        "restaurant_preparation_time_min",
        TARGET
    ]].to_string(index=False)
)

# ==========================================
# 8. TRAINING BASELINE
# ==========================================

print("\nTRAINING BASELINE")

median_delivery_time = float(
    train[TARGET].median()
)

print(
    "Median baseline prediction:",
    median_delivery_time
)

# ==========================================
# 9. SAVE AUDIT REPORT
# ==========================================

passed = sum(
    item["passed"] for item in checks
)

failed = len(checks) - passed

report = {
    "dataset_version": "3.0",
    "dataset_type": "Synthetic",
    "training_records": len(train),
    "validation_records": len(validation),
    "testing_records": len(test),
    "total_checks": len(checks),
    "passed_checks": passed,
    "failed_checks": failed,
    "feature_overlaps": overlaps,
    "training_median_baseline": median_delivery_time,
    "training_outliers": {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "count": len(outliers),
        "percentage": float(outlier_percentage)
    },
    "checks": checks
}

report_path = REPORT_DIR / "dataset_audit.json"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 65)
print("FINAL AUDIT RESULT")
print("=" * 65)

print("Total checks:", len(checks))
print("Passed checks:", passed)
print("Failed checks:", failed)

print("\nReport saved:", report_path)

if failed == 0:
    print("\nDATA QUALITY AUDIT PASSED")
else:
    print("\nDATA QUALITY AUDIT NEEDS REVIEW")

print("=" * 65)
