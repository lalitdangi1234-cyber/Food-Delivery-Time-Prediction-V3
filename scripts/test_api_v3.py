
from pathlib import Path
from copy import deepcopy
import json
import math

import requests

# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports" / "v3"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    REPORT_DIR / "api_test_report_v3.json"
)

with open(
    BASE_DIR
    / "frontend"
    / "public"
    / "reports_v3"
    / "model_evaluation.json",
    encoding="utf-8"
) as file:

    model_report = json.load(file)

EXPECTED_PREDICTION = round(
    model_report["sample_prediction_min"], 1
)

SAMPLE = {
    "delivery_person_age": 30,
    "delivery_person_rating": 3.7,
    "distance_km": 2.42,
    "restaurant_preparation_time_min": 15,
    "traffic_level": "Medium",
    "weather": "Rainy",
    "vehicle_type": "Motorcycle",
    "order_hour": 16,
    "is_weekend": 0,
    "is_festival": 0,
    "multiple_deliveries": 0
}

results = []

print("=" * 70)
print("FOOD DELIVERY V3.0 - API VALIDATION TESTING")
print("=" * 70)


# ==========================================
# TEST RESULT FUNCTION
# ==========================================

def record(name, passed, expected, actual):

    passed = bool(passed)

    results.append({
        "test": name,
        "passed": passed,
        "expected": expected,
        "actual": actual
    })

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name} | "
        f"Expected: {expected} | Actual: {actual}"
    )


# ==========================================
# GET ENDPOINT TESTING
# ==========================================

endpoints = [
    "/",
    "/health",
    "/api/config",
    "/api/model-performance",
    "/api/dataset",
    "/api/feature-importance",
    "/api/error-analysis",
    "/api/graphs",
    "/docs",
    "/openapi.json"
]

print("\nGET ENDPOINT TESTS")
print("-" * 70)

for endpoint in endpoints:

    try:

        response = requests.get(
            BASE_URL + endpoint,
            timeout=15
        )

        record(
            endpoint,
            response.status_code == 200,
            200,
            response.status_code
        )

    except requests.RequestException as error:

        record(
            endpoint,
            False,
            200,
            str(error)
        )


# ==========================================
# METADATA VERIFICATION
# ==========================================

print("\nMODEL METADATA TESTS")
print("-" * 70)

try:

    health = requests.get(
        BASE_URL + "/health",
        timeout=15
    ).json()

    config = requests.get(
        BASE_URL + "/api/config",
        timeout=15
    ).json()

    graphs = requests.get(
        BASE_URL + "/api/graphs",
        timeout=15
    ).json()

    checks = [
        (
            "Model loaded",
            health.get("model_loaded"),
            True
        ),
        (
            "Model version",
            config.get("model_version"),
            "3.0"
        ),
        (
            "Dataset type",
            config.get("dataset_type"),
            "Synthetic"
        ),
        (
            "Total dataset records",
            config["dataset"]["total_records"],
            10000
        ),
        (
            "Final training records",
            config["dataset"]["final_training_records"],
            8500
        ),
        (
            "Test records",
            config["dataset"]["testing_records"],
            1500
        ),
        (
            "Input features",
            config.get("total_features"),
            11
        ),
        (
            "Total graphs",
            graphs.get("total_graphs"),
            28
        )
    ]

    for name, actual, expected in checks:

        record(
            name,
            actual == expected,
            expected,
            actual
        )

    actual_r2 = config["evaluation"]["test_r2"]

    expected_r2 = model_report["metrics"]["test_r2"]

    record(
        "Test R2 matches report",
        math.isclose(actual_r2, expected_r2),
        expected_r2,
        actual_r2
    )

except Exception as error:

    record(
        "Metadata verification",
        False,
        "Valid metadata",
        str(error)
    )


# ==========================================
# PREDICTION TEST FUNCTION
# ==========================================

def test_prediction(
    name,
    changes=None,
    remove_fields=None,
    expected_status=200,
    expected_warning=False,
    expected_prediction=None
):

    payload = deepcopy(SAMPLE)

    if changes:

        payload.update(changes)

    if remove_fields:

        for field in remove_fields:

            payload.pop(field, None)

    try:

        response = requests.post(
            BASE_URL + "/predict",
            json=payload,
            timeout=15
        )

        passed = (
            response.status_code == expected_status
        )

        actual = str(response.status_code)

        if response.status_code == 200:

            data = response.json()

            prediction = data.get(
                "predicted_delivery_time_min"
            )

            valid_prediction = (
                isinstance(prediction, (int, float))
                and not isinstance(prediction, bool)
                and math.isfinite(prediction)
                and prediction > 0
            )

            passed = passed and valid_prediction

            passed = (
                passed
                and data.get("model_version") == "3.0"
                and data.get("dataset_type") == "Synthetic"
            )

            warnings = data.get("warnings", [])

            passed = (
                passed
                and bool(warnings) == expected_warning
            )

            if expected_prediction is not None:

                passed = (
                    passed
                    and valid_prediction
                    and math.isclose(
                        prediction,
                        expected_prediction,
                        abs_tol=0.01
                    )
                )

            actual += (
                f", prediction={prediction}, "
                f"warnings={len(warnings)}"
            )

        record(
            name,
            passed,
            expected_status,
            actual
        )

    except Exception as error:

        record(
            name,
            False,
            expected_status,
            str(error)
        )


# ==========================================
# VALID INPUT TESTS
# ==========================================

print("\nVALID INPUT TESTS")
print("-" * 70)

test_prediction(
    "Default sample prediction",
    expected_prediction=EXPECTED_PREDICTION
)

test_prediction(
    "Weekend delivery",
    {"is_weekend": 1}
)

test_prediction(
    "Festival delivery",
    {"is_festival": 1}
)

test_prediction(
    "Multiple deliveries",
    {"multiple_deliveries": 1}
)

test_prediction(
    "Bicycle delivery",
    {"vehicle_type": "Bicycle"}
)

test_prediction(
    "Heavy traffic",
    {"traffic_level": "Jam"}
)

test_prediction(
    "Foggy weather",
    {"weather": "Foggy"}
)

test_prediction(
    "Minimum training distance",
    {"distance_km": 0.5}
)

test_prediction(
    "Maximum training distance",
    {"distance_km": 18.0}
)


# ==========================================
# OUTSIDE TRAINING RANGE TESTS
# ==========================================

print("\nTRAINING RANGE WARNING TESTS")
print("-" * 70)

warning_tests = [
    (
        "Distance outside training range",
        {"distance_km": 25.0}
    ),
    (
        "Age outside training range",
        {"delivery_person_age": 60}
    ),
    (
        "Rating outside training range",
        {"delivery_person_rating": 2.0}
    ),
    (
        "Preparation outside training range",
        {"restaurant_preparation_time_min": 40}
    ),
    (
        "Zero preparation time",
        {"restaurant_preparation_time_min": 0}
    ),
    (
        "Hour outside training range",
        {"order_hour": 3}
    )
]

for name, changes in warning_tests:

    test_prediction(
        name,
        changes,
        expected_warning=True
    )


# ==========================================
# INVALID INPUT TESTS
# ==========================================

print("\nINVALID INPUT TESTS")
print("-" * 70)

invalid_tests = [
    (
        "Negative distance",
        {"distance_km": -5}
    ),
    (
        "Zero distance",
        {"distance_km": 0}
    ),
    (
        "Invalid age",
        {"delivery_person_age": 15}
    ),
    (
        "Age above allowed range",
        {"delivery_person_age": 80}
    ),
    (
        "Invalid rating",
        {"delivery_person_rating": 6}
    ),
    (
        "Negative preparation time",
        {"restaurant_preparation_time_min": -10}
    ),
    (
        "Invalid traffic category",
        {"traffic_level": "Extreme"}
    ),
    (
        "Invalid weather category",
        {"weather": "Snow"}
    ),
    (
        "Invalid vehicle category",
        {"vehicle_type": "Car"}
    ),
    (
        "Invalid order hour",
        {"order_hour": 25}
    ),
    (
        "Invalid weekend flag",
        {"is_weekend": 2}
    ),
    (
        "Invalid festival flag",
        {"is_festival": -1}
    ),
    (
        "Invalid multiple delivery flag",
        {"multiple_deliveries": 3}
    ),
    (
        "Text instead of distance",
        {"distance_km": "abc"}
    ),
    (
        "Numeric string instead of number",
        {"distance_km": "5.5"}
    ),
    (
        "Null distance",
        {"distance_km": None}
    ),
    (
        "Boolean instead of age",
        {"delivery_person_age": True}
    ),
    (
        "Boolean instead of binary integer",
        {"is_weekend": True}
    ),
    (
        "Unexpected input field",
        {"unknown_feature": 123}
    ),
    (
        "Fractional age",
        {"delivery_person_age": 30.5}
    )
]

for name, changes in invalid_tests:

    test_prediction(
        name,
        changes,
        expected_status=422
    )

test_prediction(
    "Missing distance field",
    remove_fields=["distance_km"],
    expected_status=422
)

test_prediction(
    "Missing weather field",
    remove_fields=["weather"],
    expected_status=422
)


# ==========================================
# FINAL TEST SUMMARY
# ==========================================

total = len(results)

passed = sum(
    item["passed"] for item in results
)

failed = total - passed

summary = {
    "project": "Food Delivery Time Prediction",
    "version": "3.0",
    "total_tests": total,
    "passed": passed,
    "failed": failed,
    "pass_percentage": (
        passed / total * 100
        if total else 0
    ),
    "results": results
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL API TEST SUMMARY")
print("=" * 70)

print("Total tests:", total)
print("Passed:", passed)
print("Failed:", failed)

print(
    "Pass percentage:",
    round(summary["pass_percentage"], 2),
    "%"
)

print(
    "Final status:",
    "ALL TESTS PASSED"
    if failed == 0
    else "SOME TESTS FAILED"
)

print("Report:", REPORT_PATH)

print("=" * 70)

if failed:

    print("\nFAILED TESTS:")

    for result in results:

        if not result["passed"]:

            print("-", result["test"])

raise SystemExit(1 if failed else 0)
