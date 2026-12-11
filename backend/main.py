
from pathlib import Path
from typing import Literal
import json
import math
import os

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "food_delivery_v3_model.pkl"
)

REPORT_PATH = (
    BASE_DIR
    / "frontend"
    / "public"
    / "reports_v3"
    / "model_evaluation.json"
)

PROJECT_NAME = "Food Delivery Time Prediction"

MODEL_NAME = "Tuned Gradient Boosting Regressor"

MODEL_VERSION = "3.0"

DATASET_TYPE = "Synthetic"


# ==========================================
# 2. MODEL INPUT FEATURES
# ==========================================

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

BINARY_FEATURES = [
    "is_weekend",
    "is_festival",
    "multiple_deliveries"
]


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.is_file():

    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

if list(model.feature_names_in_) != FEATURES:

    raise RuntimeError(
        "Model input features do not match API features."
    )


# ==========================================
# 4. LOAD MODEL EVALUATION REPORT
# ==========================================

if not REPORT_PATH.is_file():

    raise FileNotFoundError(
        f"Evaluation report not found: {REPORT_PATH}"
    )

with open(
    REPORT_PATH,
    "r",
    encoding="utf-8"
) as file:

    report = json.load(file)

if report["version"] != MODEL_VERSION:

    raise RuntimeError(
        "Model and evaluation report versions do not match."
    )

if report["selected_model"] != MODEL_NAME:

    raise RuntimeError(
        "Unexpected model name in evaluation report."
    )

if report["dataset_type"] != DATASET_TYPE:

    raise RuntimeError(
        "Unexpected dataset type."
    )

DATASET = report["dataset"]

METRICS = report["metrics"]

ERROR_ANALYSIS = report["error_analysis"]

LIMITATIONS = report["limitations"]

MODEL_METRICS = {

    **METRICS,

    "total_records":
        DATASET["total_records"],

    "training_records":
        DATASET["final_training_records"],

    "original_training_records":
        DATASET["training_records"],

    "validation_records":
        DATASET["validation_records"],

    "testing_records":
        DATASET["testing_records"]
}


# ==========================================
# 5. STARTUP MODEL VERIFICATION
# ==========================================

startup_sample = pd.DataFrame([{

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

startup_prediction = float(
    model.predict(startup_sample)[0]
)

expected_prediction = float(
    report["sample_prediction_min"]
)

if not math.isclose(
    startup_prediction,
    expected_prediction,
    rel_tol=1e-7,
    abs_tol=1e-7
):

    raise RuntimeError(
        "Model prediction does not match evaluation report."
    )

print("=" * 65)

print("FOOD DELIVERY TIME PREDICTION V3.0")

print("=" * 65)

print("Model:", MODEL_NAME)

print("Version:", MODEL_VERSION)

print("Dataset:", DATASET_TYPE)

print("Features:", len(FEATURES))

print("Training records:", DATASET["final_training_records"])

print("Testing records:", DATASET["testing_records"])

print("Test R2:", round(METRICS["test_r2"], 4))

print("Test MAE:", round(METRICS["test_mae"], 4))

print("Test RMSE:", round(METRICS["test_rmse"], 4))

print("Sample prediction:", round(startup_prediction, 1))

print("Startup verification: PASS")

print("=" * 65)


# ==========================================
# 6. FASTAPI APPLICATION
# ==========================================

app = FastAPI(

    title=PROJECT_NAME,

    description=(
        "Machine Learning API for food delivery "
        "time estimation using a tuned Gradient "
        "Boosting Regressor trained on synthetic data."
    ),

    version=MODEL_VERSION
)


# ==========================================
# 7. CORS CONFIGURATION
# ==========================================

allowed_origins = [

    "http://localhost:5173",

    "http://127.0.0.1:5173",

    "http://localhost:5500",

    "http://127.0.0.1:5500"
]

production_origins = os.getenv(
    "ALLOWED_ORIGINS",
    ""
)

allowed_origins.extend([

    origin.strip().rstrip("/")

    for origin in production_origins.split(",")

    if origin.strip()
])

allowed_origins = list(
    dict.fromkeys(allowed_origins)
)

app.add_middleware(

    CORSMiddleware,

    allow_origins=allowed_origins,

    allow_credentials=False,

    allow_methods=["GET", "POST"],

    allow_headers=["*"]
)


# ==========================================
# 8. INPUT VALIDATION SCHEMA
# ==========================================

class DeliveryInput(BaseModel):

    model_config = ConfigDict(

        extra="forbid",

        allow_inf_nan=False,

        strict=True
    )

    delivery_person_age: int = Field(
        ge=18,
        le=70
    )

    delivery_person_rating: float = Field(
        ge=1,
        le=5
    )

    distance_km: float = Field(
        gt=0
    )

    restaurant_preparation_time_min: float = Field(
        ge=0
    )

    traffic_level: Literal[
        "Low",
        "Medium",
        "High",
        "Jam"
    ]

    weather: Literal[
        "Clear",
        "Cloudy",
        "Foggy",
        "Rainy"
    ]

    vehicle_type: Literal[
        "Bicycle",
        "Motorcycle",
        "Scooter"
    ]

    order_hour: int = Field(
        ge=0,
        le=23
    )

    is_weekend: int = Field(
        ge=0,
        le=1
    )

    is_festival: int = Field(
        ge=0,
        le=1
    )

    multiple_deliveries: int = Field(
        ge=0,
        le=1
    )


# ==========================================
# 9. PREPARE MODEL INPUT
# ==========================================

def prepare_model_input(
    data: DeliveryInput
):

    input_dict = data.model_dump()

    # API receives 0 or 1.
    # Model expects "No" or "Yes".

    for feature in BINARY_FEATURES:

        input_dict[feature] = (

            "Yes"

            if input_dict[feature] == 1

            else "No"
        )

    return pd.DataFrame(

        [input_dict],

        columns=FEATURES
    )


# ==========================================
# 10. TRAINING RANGE WARNINGS
# ==========================================

def get_input_warnings(
    data: DeliveryInput
):

    training_ranges = {

        "delivery_person_age": (18, 50),

        "delivery_person_rating": (2.5, 5.0),

        "distance_km": (0.5, 18.0),

        "restaurant_preparation_time_min": (5, 30),

        "order_hour": (8, 22)
    }

    values = data.model_dump()

    warnings = []

    for feature, bounds in (
        training_ranges.items()
    ):

        minimum, maximum = bounds

        value = values[feature]

        if not minimum <= value <= maximum:

            readable_name = (
                feature.replace("_", " ").title()
            )

            warnings.append(

                f"{readable_name} is outside the "
                f"synthetic training range "
                f"({minimum} to {maximum}). "
                "Prediction may be unreliable."
            )

    return warnings


# ==========================================
# 11. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {

        "message": "Food Delivery Prediction API",

        "project": PROJECT_NAME,

        "version": MODEL_VERSION,

        "model": MODEL_NAME,

        "dataset_type": DATASET_TYPE,

        "status": "running",

        "documentation": "/docs",

        "health": "/health"
    }


# ==========================================
# 12. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded": True,

        "model_version": MODEL_VERSION,

        "dataset_type": DATASET_TYPE,

        "startup_verification": "passed"
    }


# ==========================================
# 13. API CONFIGURATION
# ==========================================

@app.get("/api/config")
def get_config():

    return {

        "project": PROJECT_NAME,

        "model": MODEL_NAME,

        "model_version": MODEL_VERSION,

        "model_type": "Regression",

        "dataset_type": DATASET_TYPE,

        "prediction_target": "Delivery Time",

        "unit": "minutes",

        "total_features": len(FEATURES),

        "features": FEATURES,

        "dataset": DATASET,

        "evaluation": MODEL_METRICS,

        "error_analysis": ERROR_ANALYSIS,

        "total_graphs": len(report["graphs"]),

        "limitations": LIMITATIONS
    }


# ==========================================
# 14. MODEL PERFORMANCE ENDPOINT
# ==========================================

@app.get("/api/model-performance")
def get_model_performance():

    return {

        "selected_model": MODEL_NAME,

        "version": MODEL_VERSION,

        "dataset_type": DATASET_TYPE,

        "metrics": MODEL_METRICS,

        "hyperparameters":
            report["hyperparameters"],

        "initial_model_comparison":
            report["initial_model_comparison"],

        "tuned_model_comparison":
            report["tuned_model_comparison"],

        "error_analysis":
            ERROR_ANALYSIS,

        "extreme_delivery_analysis":
            report["extreme_delivery_analysis"],

        "limitations": LIMITATIONS
    }


# ==========================================
# 15. DATASET INFORMATION ENDPOINT
# ==========================================

@app.get("/api/dataset")
def get_dataset():

    return {

        "dataset_type": DATASET_TYPE,

        **DATASET,

        "target": "delivery_time_min",

        "features": FEATURES,

        "source_description": (
            "Reproducible project-owned Python "
            "simulation. No real customer or "
            "delivery records are used."
        ),

        "limitations": LIMITATIONS
    }


# ==========================================
# 16. FEATURE IMPORTANCE ENDPOINT
# ==========================================

@app.get("/api/feature-importance")
def get_feature_importance():

    return {

        "model": MODEL_NAME,

        "version": MODEL_VERSION,

        "method": "Permutation Importance",

        "unit": "Increase in MAE (minutes)",

        "evaluation_dataset": "Synthetic test data",

        "features": report["feature_importance"]
    }


# ==========================================
# 17. ERROR ANALYSIS ENDPOINT
# ==========================================

@app.get("/api/error-analysis")
def get_error_analysis():

    return {

        "model_version": MODEL_VERSION,

        "dataset_type": DATASET_TYPE,

        "summary": ERROR_ANALYSIS,

        "group_analysis":
            report["group_error_analysis"],

        "extreme_delivery_analysis":
            report["extreme_delivery_analysis"]
    }


# ==========================================
# 18. GRAPH INFORMATION ENDPOINT
# ==========================================

@app.get("/api/graphs")
def get_graphs():

    return {

        "version": MODEL_VERSION,

        "total_graphs": len(report["graphs"]),

        "evaluation_graphs": 16,

        "eda_graphs": 12,

        "frontend_relative_directory": "reports_v3/",

        "graphs": report["graphs"]
    }


# ==========================================
# 19. DELIVERY TIME PREDICTION
# ==========================================

@app.post("/predict")
def predict_delivery_time(
    data: DeliveryInput
):

    try:

        input_df = prepare_model_input(
            data
        )

        prediction = float(
            model.predict(input_df)[0]
        )

        if (
            not math.isfinite(prediction)
            or prediction <= 0
        ):

            raise HTTPException(

                status_code=500,

                detail="Invalid model prediction."
            )

        warnings = get_input_warnings(
            data
        )

        return {

            "predicted_delivery_time_min":
                round(prediction, 1),

            "unit": "minutes",

            "model": MODEL_NAME,

            "model_version": MODEL_VERSION,

            "dataset_type": DATASET_TYPE,

            "warnings": warnings,

            "disclaimer": (
                "Estimate generated by a model "
                "trained on synthetic data. "
                "Real-world accuracy has not "
                "been established."
            )
        }

    except HTTPException:

        raise

    except Exception as error:

        print(
            "Prediction error:",
            str(error)
        )

        raise HTTPException(

            status_code=500,

            detail="Prediction could not be completed."
        ) from error
