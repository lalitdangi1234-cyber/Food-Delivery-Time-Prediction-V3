
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
TOTAL_RECORDS = 10000

rng = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "synthetic_v3"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. GENERATE INPUT FEATURES
# ==========================================

n = TOTAL_RECORDS

age = rng.integers(18, 51, n)

rating = np.round(
    np.clip(rng.normal(4.2, 0.5, n), 2.5, 5.0),
    1
)

distance = np.round(
    np.clip(rng.gamma(2.5, 3.0, n), 0.5, 18.0),
    2
)

order_hour = rng.choice(
    np.arange(8, 23),
    size=n,
    p=np.array([
        2, 2, 3, 4, 8,
        10, 8, 5, 4, 5,
        10, 12, 12, 10, 5
    ]) / 100
)

weekend = rng.choice(
    ["Yes", "No"],
    size=n,
    p=[0.29, 0.71]
)

festival = rng.choice(
    ["Yes", "No"],
    size=n,
    p=[0.08, 0.92]
)

weather = rng.choice(
    ["Clear", "Cloudy", "Rainy", "Foggy"],
    size=n,
    p=[0.55, 0.23, 0.17, 0.05]
)

vehicle = rng.choice(
    ["Motorcycle", "Scooter", "Bicycle"],
    size=n,
    p=[0.55, 0.35, 0.10]
)

# ==========================================
# 3. TRAFFIC GENERATION
# ==========================================

peak_hour = np.isin(
    order_hour,
    [12, 13, 14, 18, 19, 20, 21]
)

traffic_score = (
    rng.normal(0, 1, n)
    + peak_hour * 0.9
    + (weekend == "Yes") * 0.3
    + (festival == "Yes") * 0.8
    + (weather == "Rainy") * 0.5
)

traffic = np.select(
    [
        traffic_score < -0.5,
        traffic_score < 0.7,
        traffic_score < 1.8
    ],
    ["Low", "Medium", "High"],
    default="Jam"
)

# ==========================================
# 4. RESTAURANT PREPARATION TIME
# ==========================================

prep_time = np.rint(
    np.clip(
        rng.normal(15, 5, n)
        + peak_hour * 3
        + (festival == "Yes") * 4,
        5,
        30
    )
).astype(int)

# ==========================================
# 5. MULTIPLE DELIVERIES
# ==========================================

multiple_probability = (
    0.12
    + peak_hour * 0.15
    + (festival == "Yes") * 0.10
)

multiple_deliveries = np.where(
    rng.random(n) < multiple_probability,
    "Yes",
    "No"
)

# ==========================================
# 6. VEHICLE SPEED
# ==========================================

vehicle_speed = pd.Series(vehicle).map({
    "Motorcycle": 32,
    "Scooter": 27,
    "Bicycle": 15
}).to_numpy(dtype=float)

vehicle_speed *= rng.uniform(0.85, 1.15, n)

# ==========================================
# 7. TRAFFIC AND WEATHER EFFECT
# ==========================================

traffic_factor = pd.Series(traffic).map({
    "Low": 1.00,
    "Medium": 1.25,
    "High": 1.60,
    "Jam": 2.10
}).to_numpy()

weather_factor = pd.Series(weather).map({
    "Clear": 1.00,
    "Cloudy": 1.05,
    "Rainy": 1.25,
    "Foggy": 1.35
}).to_numpy()

# ==========================================
# 8. TRAVEL TIME
# ==========================================

travel_time = (
    distance / vehicle_speed
) * 60

travel_time = (
    travel_time
    * traffic_factor
    * weather_factor
)

# ==========================================
# 9. ADDITIONAL DELIVERY DELAYS
# ==========================================

rating_delay = (5 - rating) * 1.5

weekend_delay = np.where(
    weekend == "Yes", 2.0, 0.0
)

festival_delay = np.where(
    festival == "Yes", 5.0, 0.0
)

multiple_delay = np.where(
    multiple_deliveries == "Yes",
    rng.uniform(4, 12, n),
    0
)

pickup_delay = rng.uniform(2, 6, n)

random_noise = rng.normal(
    0,
    3 + distance * 0.15,
    n
)

unexpected_delay = np.where(
    rng.random(n) < 0.05,
    rng.uniform(5, 18, n),
    0
)

# ==========================================
# 10. TARGET VARIABLE
# ==========================================

delivery_time = (
    prep_time
    + travel_time
    + rating_delay
    + weekend_delay
    + festival_delay
    + multiple_delay
    + pickup_delay
    + random_noise
    + unexpected_delay
)

delivery_time = np.round(
    np.maximum(delivery_time, 8),
    1
)

# ==========================================
# 11. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame({
    "order_id": np.arange(1, n + 1),
    "delivery_person_age": age,
    "delivery_person_rating": rating,
    "distance_km": distance,
    "restaurant_preparation_time_min": prep_time,
    "traffic_level": traffic,
    "weather": weather,
    "vehicle_type": vehicle,
    "order_hour": order_hour,
    "is_weekend": weekend,
    "is_festival": festival,
    "multiple_deliveries": multiple_deliveries,
    "delivery_time_min": delivery_time
})

# ==========================================
# 12. SHUFFLE AND SPLIT
# ==========================================

df = df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

train_df = df.iloc[:7000].copy()

validation_df = df.iloc[7000:8500].copy()

test_df = df.iloc[8500:].copy()

# ==========================================
# 13. DATA QUALITY CHECKS
# ==========================================

assert len(df) == 10000
assert df.isnull().sum().sum() == 0
assert df["order_id"].is_unique
assert (df["delivery_time_min"] > 0).all()

assert set(train_df["order_id"]).isdisjoint(
    validation_df["order_id"]
)

assert set(train_df["order_id"]).isdisjoint(
    test_df["order_id"]
)

assert set(validation_df["order_id"]).isdisjoint(
    test_df["order_id"]
)

# ==========================================
# 14. SAVE DATASET
# ==========================================

df.to_csv(
    DATA_DIR / "food_delivery_full.csv",
    index=False
)

train_df.to_csv(
    DATA_DIR / "food_delivery_train.csv",
    index=False
)

validation_df.to_csv(
    DATA_DIR / "food_delivery_validation.csv",
    index=False
)

test_df.to_csv(
    DATA_DIR / "food_delivery_test.csv",
    index=False
)

# ==========================================
# 15. DATASET METADATA
# ==========================================

metadata = {
    "project": "Food Delivery Time Prediction",
    "dataset_version": "3.0",
    "dataset_type": "Synthetic",
    "source": "Project-owned Python simulation",
    "generator": "scripts/generate_dataset.py",
    "random_seed": SEED,
    "total_records": len(df),
    "training_records": len(train_df),
    "validation_records": len(validation_df),
    "testing_records": len(test_df),
    "input_features": 11,
    "target": "delivery_time_min",
    "missing_values": int(
        df.isnull().sum().sum()
    ),
    "limitations": [
        "Artificially generated dataset.",
        "No real customer or delivery records used.",
        "Simulation assumptions are not externally validated.",
        "Model performance does not establish real-world accuracy."
    ]
}

with open(
    DATA_DIR / "dataset_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# ==========================================
# 16. FINAL REPORT
# ==========================================

print("=" * 60)
print("FOOD DELIVERY SYNTHETIC DATASET V3.0")
print("=" * 60)

print("Total records:", len(df))
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))
print("Total columns:", len(df.columns))
print("Input features:", 11)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate order IDs:", df["order_id"].duplicated().sum())

print("\nDELIVERY TIME STATISTICS")
print(df["delivery_time_min"].describe())

print("\nTRAFFIC DISTRIBUTION")
print(df["traffic_level"].value_counts())

print("\nWEATHER DISTRIBUTION")
print(df["weather"].value_counts())

print("\nVEHICLE DISTRIBUTION")
print(df["vehicle_type"].value_counts())

print("\nFIRST FIVE RECORDS")
print(df.head().to_string(index=False))

print("\nDataset location:")
print(DATA_DIR)

print("\nDataset generated successfully!")
print("=" * 60)
