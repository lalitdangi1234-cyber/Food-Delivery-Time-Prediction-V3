# Food Delivery Time Prediction — V3.0

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Application-22c55e?style=for-the-badge)](https://food-delivery-time-prediction-v3.onrender.com)
[![Backend API](https://img.shields.io/badge/Backend%20API-FastAPI-009688?style=for-the-badge&logo=fastapi)](https://food-delivery-time-prediction-v3-api.onrender.com)
[![API Docs](https://img.shields.io/badge/API%20Docs-Swagger-85EA2D?style=for-the-badge&logo=swagger)](https://food-delivery-time-prediction-v3-api.onrender.com/docs)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![Vite](https://img.shields.io/badge/Vite-Build-646CFF)
![Version](https://img.shields.io/badge/Version-3.0-success)
![Dataset](https://img.shields.io/badge/Dataset-Synthetic-yellow)
![API Tests](https://img.shields.io/badge/API%20Tests-56%20Passed-success)
![Build](https://img.shields.io/badge/Build-Passing-success)

## Project Overview

Food Delivery Time Prediction is an end-to-end
Machine Learning application designed to estimate
food delivery time using delivery distance,
traffic conditions, weather, vehicle type,
restaurant preparation time and other
delivery-related features.

Version 3.0 introduces a reproducible synthetic
dataset, comprehensive exploratory data analysis,
multiple regression algorithms, hyperparameter
optimization, detailed model evaluation,
a FastAPI backend and an interactive React dashboard.

The project demonstrates a complete Machine
Learning development lifecycle, from dataset
generation to prediction API integration.

> Important: This project uses synthetic data.
> Evaluation metrics represent performance on
> synthetic test records only. Real-world
> prediction accuracy has not been established.

---

## Project Highlights

- 10,000 reproducible synthetic delivery records
- 11 Machine Learning input features
- 63 successful dataset auditing checks
- 9 regression and baseline models
- 3 hyperparameter-optimized algorithms
- 300 hyperparameter search cross-validation fits
- 5-fold cross-validation
- Independent reserved synthetic test split
- Tuned Gradient Boosting Regressor
- 28 analytical and evaluation graphs
- 56 successful automated API tests
- FastAPI REST API
- Interactive React dashboard
- Responsive user interface
- Prediction input validation
- Out-of-training-range warnings
- Dynamic model performance visualization
- Graph filtering, expansion and download

---

## Model Performance

### Final Selected Model

**Tuned Gradient Boosting Regressor**

| Evaluation Metric | Result |
|---|---:|
| Test R² Score | 0.9280 |
| Test MAE | 4.6658 minutes |
| Test RMSE | 6.1074 minutes |
| Test MSE | 37.2999 |
| Test MAPE | 9.7449% |
| Development R² | 0.9430 |
| Development MAE | 4.1426 minutes |
| Development RMSE | 5.4313 minutes |
| R² Generalization Gap | 0.0150 |
| Median Baseline MAE | 16.6626 minutes |
| Baseline MAE Improvement | 72.00% |

The selected model reduces Mean Absolute Error
by approximately 72% compared with the median
prediction baseline on the reserved synthetic
test dataset.

R² measures the proportion of target variance
explained by the regression model. It should
not be interpreted as classification accuracy.

---

## Prediction Error Analysis

| Error Tolerance | Test Predictions |
|---|---:|
| Within ±5 minutes | 63.07% |
| Within ±10 minutes | 90.87% |
| Within ±15 minutes | 97.60% |
| Median Absolute Error | 3.7256 minutes |
| 90th Percentile Error | 9.5453 minutes |
| 95th Percentile Error | 12.1589 minutes |
| Maximum Absolute Error | 30.0794 minutes |
| Non-positive Predictions | 0 |

These results describe model performance on
synthetic test records and are not guarantees
of real-world delivery performance.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Backend | FastAPI |
| ASGI Server | Uvicorn |
| Input Validation | Pydantic |
| Model Serialization | Joblib |
| Frontend | React |
| Build Tool | Vite |
| Styling | CSS |
| API Testing | Python Requests |
| Version Control | Git and GitHub |

---

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Dataset Generation] --> B[Dataset Auditing]
    B --> C[Train Validation Test Split]
    C --> D[Training Data EDA]
    D --> E[Feature Preprocessing]
    E --> F[Initial Model Training]
    F --> G[Cross Validation]
    G --> H[Hyperparameter Optimization]
    H --> I[Validation Based Model Selection]
    I --> J[Final Model Training]
    J --> K[Reserved Test Evaluation]
    K --> L[Serialized ML Pipeline]
    K --> M[Evaluation Reports]
    L --> N[FastAPI Backend]
    N --> O[React Dashboard]
    M --> O
    O --> P[Delivery Time Prediction]
```

---

## Dataset Information

The V3.0 dataset is generated using a
project-owned Python simulation.

No real customer or food delivery records
are used.

| Dataset Property | Value |
|---|---|
| Dataset Type | Synthetic |
| Total Records | 10,000 |
| Total Columns | 13 |
| Input Features | 11 |
| Target Variable | delivery_time_min |
| Random Seed | 42 |
| Missing Values | 0 |
| Duplicate Order IDs | 0 |
| Dataset Audit Checks | 63 Passed |

### Dataset Distribution

```mermaid
pie showData
    title Dataset Distribution
    "Training - 7000" : 70
    "Validation - 1500" : 15
    "Testing - 1500" : 15
```

| Dataset Split | Records | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Testing | 1,500 | 15% |
| Total | 10,000 | 100% |

After model selection, the final pipeline
was trained using the combined training
and validation datasets containing 8,500
records.

The remaining 1,500 synthetic records were
reserved for final model evaluation and
were not used for model selection.

---

## Input Features

| Feature | Type | Description |
|---|---|---|
| delivery_person_age | Numerical | Delivery person's age |
| delivery_person_rating | Numerical | Delivery person's rating |
| distance_km | Numerical | Delivery distance |
| restaurant_preparation_time_min | Numerical | Food preparation time |
| traffic_level | Categorical | Low, Medium, High or Jam |
| weather | Categorical | Clear, Cloudy, Rainy or Foggy |
| vehicle_type | Categorical | Motorcycle, Scooter or Bicycle |
| order_hour | Numerical | Hour of the order |
| is_weekend | Binary | Weekend indicator |
| is_festival | Binary | Festival indicator |
| multiple_deliveries | Binary | Multiple delivery indicator |

### Target Variable

`delivery_time_min`

The target represents the simulated total
delivery duration in minutes.

The order ID is excluded from model training.

---

## Synthetic Dataset Generation

The dataset generation script simulates
delivery conditions using:

- Delivery distance
- Vehicle-dependent travel speed
- Traffic intensity
- Weather conditions
- Restaurant preparation time
- Peak ordering hours
- Weekend and festival conditions
- Multiple delivery assignments
- Pickup delays
- Random delivery delays
- Statistical noise

A fixed random seed provides reproducible
dataset generation.

These assumptions are educational simulation
rules and have not been independently
validated against real delivery operations.

---

## Data Preprocessing

The preprocessing pipeline includes:

### Numerical Features

- Median imputation
- StandardScaler

### Categorical Features

- Most frequent value imputation
- OneHotEncoder
- Unknown category handling

### Machine Learning Pipeline

```mermaid
flowchart LR
    A[Input Data] --> B[ColumnTransformer]
    B --> C[Numerical Pipeline]
    B --> D[Categorical Pipeline]
    C --> E[Combined Features]
    D --> E
    E --> F[Gradient Boosting Regressor]
    F --> G[Predicted Delivery Time]
```

Preprocessing is integrated with the
regression estimator using a Scikit-learn
Pipeline.

This ensures consistent preprocessing
during training and prediction.

---

## Machine Learning Algorithms

Nine initial models were evaluated.

| Algorithm | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Median Baseline | 16.5107 | 23.7747 | -0.0320 |
| Linear Regression | 6.4903 | 9.6959 | 0.8284 |
| Ridge Regression | 6.4890 | 9.6963 | 0.8283 |
| K-Nearest Neighbors | 7.7010 | 11.3790 | 0.7636 |
| Decision Tree | 6.5871 | 8.9269 | 0.8545 |
| Random Forest | 5.3099 | 7.2185 | 0.9049 |
| Extra Trees | 5.2240 | 7.0524 | 0.9092 |
| Gradient Boosting | 4.8677 | 6.6634 | 0.9189 |
| Histogram Gradient Boosting | 4.7952 | 6.5518 | 0.9216 |

The top three models were selected for
hyperparameter optimization based on
validation MAE.

---

## Hyperparameter Optimization

RandomizedSearchCV was used for
hyperparameter optimization.

| Search Configuration | Value |
|---|---|
| Search Method | RandomizedSearchCV |
| Models Optimized | 3 |
| Iterations per Model | 20 |
| Cross-validation Folds | 5 |
| Total CV Fits | 300 |
| Scoring | Negative Mean Absolute Error |
| Random Seed | 42 |
| Final Selection Metric | Validation MAE |

### Tuning Results

| Algorithm | Initial MAE | Tuned MAE | Improvement |
|---|---:|---:|---:|
| Gradient Boosting | 4.8677 | 4.7186 | 3.06% |
| Histogram Gradient Boosting | 4.7952 | 4.7285 | 1.39% |
| Extra Trees | 5.2240 | 5.1072 | 2.24% |

The Tuned Gradient Boosting Regressor
was selected because it achieved the
lowest validation MAE among the
evaluated candidates.

The difference between the two leading
models is small and does not establish
statistically significant superiority.

### Selected Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 300 |
| learning_rate | 0.05 |
| max_depth | 4 |
| min_samples_split | 10 |
| min_samples_leaf | 3 |
| max_features | 0.9 |
| subsample | 0.9 |
| random_state | 42 |
| loss | squared_error |

---

## Feature Importance

Permutation importance was calculated
on the synthetic test dataset.

| Feature | Increase in MAE |
|---|---:|
| Distance | 14.0028 |
| Vehicle Type | 4.0894 |
| Traffic Level | 4.0704 |
| Preparation Time | 3.0282 |
| Multiple Deliveries | 1.4193 |
| Weather | 0.9133 |
| Festival | 0.2112 |
| Delivery Person Rating | 0.0938 |
| Weekend | 0.0923 |
| Order Hour | 0.0167 |
| Delivery Person Age | 0.0013 |

Higher values indicate greater model
dependence on a feature.

These results reflect the synthetic
data generation process and model
behavior. They do not establish
real-world causality.

---

## Exploratory Data Analysis

The project contains 12 EDA visualizations
generated using training data.

### Delivery Time Distribution

![Delivery Time Distribution](frontend/public/reports_v3/eda_01_delivery_time_distribution.png)

### Correlation Heatmap

![Correlation Heatmap](frontend/public/reports_v3/eda_03_correlation_heatmap.png)

### Distance vs Delivery Time

![Distance Analysis](frontend/public/reports_v3/eda_04_distance_vs_delivery_time.png)

### Traffic Analysis

![Traffic Analysis](frontend/public/reports_v3/eda_05_traffic_vs_delivery_time.png)

### Vehicle Analysis

![Vehicle Analysis](frontend/public/reports_v3/eda_07_vehicle_vs_delivery_time.png)

---

## Model Evaluation Visualizations

The project contains 16 model evaluation
visualizations.

### Initial Model Comparison

![Model Comparison](frontend/public/reports_v3/01_initial_model_comparison.png)

### Hyperparameter Tuning

![Hyperparameter Tuning](frontend/public/reports_v3/02_hyperparameter_tuning.png)

### Actual vs Predicted Delivery Time

![Actual vs Predicted](frontend/public/reports_v3/03_actual_vs_predicted.png)

### Residual Analysis

![Residual Analysis](frontend/public/reports_v3/04_residual_analysis.png)

### Prediction Error Tolerance

![Error Tolerance](frontend/public/reports_v3/07_prediction_error_tolerance.png)

### Feature Importance

![Feature Importance](frontend/public/reports_v3/08_feature_importance.png)

### Generalization Analysis

![Generalization Analysis](frontend/public/reports_v3/09_overfitting_analysis.png)

### Baseline Improvement

![Baseline Improvement](frontend/public/reports_v3/10_baseline_improvement.png)

### Complete Graph Collection

All 28 graphs and the structured evaluation
report are available in:

`frontend/public/reports_v3/`

---

## Backend API

The backend is developed using FastAPI.

It provides delivery time predictions,
model information, dataset statistics,
evaluation metrics and error analysis.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend and model health |
| GET | /api/config | Model configuration |
| GET | /api/model-performance | Model evaluation |
| GET | /api/dataset | Dataset information |
| GET | /api/feature-importance | Feature importance |
| GET | /api/error-analysis | Prediction error analysis |
| GET | /api/graphs | Available evaluation graphs |
| POST | /predict | Delivery time prediction |
| GET | /docs | Swagger documentation |
| GET | /redoc | ReDoc documentation |

### Sample Prediction Request

```json
{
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
```

### Sample Prediction Response

```json
{
  "predicted_delivery_time_min": 28.6,
  "unit": "minutes",
  "model": "Tuned Gradient Boosting Regressor",
  "model_version": "3.0",
  "dataset_type": "Synthetic",
  "warnings": [],
  "disclaimer": "Estimate generated by a model trained on synthetic data. Real-world accuracy has not been established."
}
```

---

## API Testing

The V3.0 backend passed 56 automated
functional validation tests.

| Test Category | Passed |
|---|---:|
| Endpoint Availability | 10 |
| Metadata Verification | 9 |
| Valid Prediction Requests | 9 |
| Input Range Warnings | 6 |
| Invalid Input Rejection | 22 |
| Total | 56 |

The tests verify API functionality,
input validation, prediction responses
and model metadata consistency.

These are functional tests and do not
represent security, load or production
reliability testing.

---

## React Dashboard

The frontend provides:

- Interactive delivery prediction form
- Real-time API health indicator
- Sample input loading
- Form reset functionality
- Prediction result display
- Model version verification
- Dataset distribution visualization
- Initial algorithm comparison
- Hyperparameter tuning comparison
- Prediction error analysis
- Feature importance visualization
- Model generalization analysis
- 28 analytical graphs
- Graph category filtering
- Full-screen graph viewing
- Graph downloading
- Dataset transparency and limitations

---
## Application Screenshots

### 1. Interactive Dashboard

![Dashboard](screenshots_v3/01_dashboard.png)

### 2. Delivery Time Prediction

![Prediction](screenshots_v3/02_prediction.png)

### 3. Dataset Distribution

![Dataset Distribution](screenshots_v3/03_dataset_distribution.png)

### 4. Machine Learning Model Comparison

![Model Comparison](screenshots_v3/04_model_comparison.png)

### 5. Hyperparameter Optimization

![Hyperparameter Tuning](screenshots_v3/05_hyperparameter_tuning.png)

### 6. Prediction Error Analysis

![Error Analysis](screenshots_v3/06_error_analysis.png)

### 7. Feature Importance

![Feature Importance](screenshots_v3/07_feature_importance.png)

### 8. Evaluation and Analytics

![Evaluation Graphs](screenshots_v3/08_evaluation_graphs.png)

### 9. Dataset Transparency and Limitations

![Dataset Transparency](screenshots_v3/09_dataset_transparency.png)

### 10. FastAPI Swagger Documentation

![API Documentation](screenshots_v3/10_api_documentation.png)

---
## Project Structure

The following represents the main
V3.0 project components.

```text
Food-Delivery-Time-Prediction/
|
|-- backend/
|   |-- __init__.py
|   |-- main.py
|   |-- requirements.txt
|
|-- frontend/
|   |-- public/
|   |   |-- favicon.svg
|   |   |-- reports_v3/
|   |       |-- model_evaluation.json
|   |       |-- 28 PNG graphs
|   |
|   |-- src/
|   |   |-- App.jsx
|   |   |-- App.css
|   |   |-- index.css
|   |   |-- main.jsx
|   |
|   |-- .env.example
|   |-- package.json
|   |-- package-lock.json
|   |-- vite.config.js
|
|-- models/
|   |-- food_delivery_v3_model.pkl
|
|-- scripts/
|   |-- generate_dataset.py
|   |-- audit_dataset_v3.py
|   |-- eda_v3.py
|   |-- train_models_v3.py
|   |-- tune_models_v3.py
|   |-- final_evaluation_v3.py
|   |-- generate_reports_v3.py
|   |-- test_api_v3.py
|
|-- dataset/           # Generated locally
|-- reports/           # Generated locally
|-- requirements.txt
|-- requirements-dev.txt
|-- .python-version
|-- .gitignore
|-- README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.12
- Node.js compatible with the project's Vite version
- npm
- Git

### 1. Clone Repository

```bash
git clone https://github.com/lalitdangi1234-cyber/Food-Delivery-Time-Prediction.git
cd Food-Delivery-Time-Prediction
```

### 2. Create Virtual Environment

```powershell
python -m venv venv
```

### 3. Activate Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install Backend Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Start Backend

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

Swagger Documentation:

http://127.0.0.1:8000/docs

### 6. Install Frontend Dependencies

Open a separate terminal.

```bash
cd frontend
npm ci
```

### 7. Configure Environment Variables

Create a `.env` file inside the
frontend directory.

```env
VITE_API_URL=http://127.0.0.1:8000
```

### 8. Start Frontend

```bash
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Frontend URL:

http://127.0.0.1:5173

---

## Reproducing the Machine Learning Workflow

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Generate the synthetic dataset:

```bash
python scripts/generate_dataset.py
```

Audit the dataset:

```bash
python scripts/audit_dataset_v3.py
```

Generate exploratory data analysis:

```bash
python scripts/eda_v3.py
```

Train and compare initial models:

```bash
python scripts/train_models_v3.py
```

Optimize the top three models:

```bash
python scripts/tune_models_v3.py
```

Perform final model evaluation:

```bash
python scripts/final_evaluation_v3.py
```

Generate evaluation reports:

```bash
python scripts/generate_reports_v3.py
```

Important:

The final evaluation script contains
overwrite protection for existing
final model and evaluation artifacts.

For a complete reproduction, use a
separate working copy and archive the
existing final artifacts before running
the final evaluation script.

Do not use final test results to
repeatedly tune or select models.

---

## Running Automated Tests

Start the FastAPI backend before
running API tests.

```bash
python scripts/test_api_v3.py
```

Expected result:

```text
Total Tests: 56
Passed: 56
Failed: 0
```

### Frontend Code Validation

```bash
cd frontend
npm run lint
npm run build
```

The V3.0 frontend passed lint validation
with zero warnings and zero errors,
and the production build completed
successfully.

---


## Deployment Status

Food Delivery Time Prediction V3.0 is publicly deployed on Render, with a React frontend and a FastAPI backend.

### Live Application

| Resource | Link |
|---|---|
| Live Website | [Launch Application](https://food-delivery-time-prediction-v3.onrender.com) |
| Backend API | [Open API](https://food-delivery-time-prediction-v3-api.onrender.com) |
| Swagger Documentation | [API Documentation](https://food-delivery-time-prediction-v3-api.onrender.com/docs) |
| API Health Check | [Check Health](https://food-delivery-time-prediction-v3-api.onrender.com/health) |
| GitHub Repository | [Source Code](https://github.com/lalitdangi1234-cyber/Food-Delivery-Time-Prediction-V3) |

### Deployment Verification

| Component | Status |
|---|---|
| Machine Learning Model | Completed |
| FastAPI Backend | Live |
| React Frontend | Live |
| GitHub Repository | Published |
| CORS Integration | Working |
| Local API Tests | 56/56 Passed |
| Live Sample Prediction | Passed - 28.6 minutes |
| Public Deployment | Completed |
| Full Browser Verification | In Progress |

### Hosting Architecture

- Frontend: React + Vite, hosted on Render Static Site.
- Backend: FastAPI, hosted on Render Web Service.
- Machine Learning: Tuned Gradient Boosting Regressor.
- Communication: HTTPS REST API with configured CORS.
- Version Control: Git and GitHub.

> **Note:** The backend uses Render's free hosting plan. Initial requests may experience cold-start delays after inactivity.

> **Dataset Disclaimer:** The model is trained and evaluated on reproducible synthetic data. Real-world delivery prediction accuracy has not been established.


## Model Limitations

- The dataset is entirely synthetic.
- Simulation assumptions may not represent
  actual food delivery operations.
- Real-world prediction accuracy has not
  been established.
- Extreme delivery times may produce
  larger prediction errors.
- Predictions outside the training feature
  ranges may be unreliable.
- Feature importance does not establish
  real-world causality.
- R² is not a classification accuracy metric.
- The reserved test set should not be
  reused for model optimization.
- Production use requires independent
  real-world validation.

---

## Future Improvements

- Validation using representative real-world
  delivery data with appropriate permissions
- Live traffic and weather integration
- Geographic and route-based features
- Prediction uncertainty estimation
- Model monitoring and drift detection
- Docker containerization
- Continuous integration and deployment
- Production performance monitoring
- Additional automated frontend tests

---

## Learning Outcomes

This project demonstrates practical
knowledge of:

- Python programming
- Synthetic data generation
- Data auditing and preprocessing
- Exploratory data analysis
- Supervised Machine Learning
- Regression algorithms
- Model comparison
- Cross-validation
- Hyperparameter optimization
- Overfitting and generalization analysis
- Regression evaluation metrics
- Feature importance
- Model serialization
- REST API development
- API testing
- React frontend development
- Full-stack Machine Learning integration

---

## Author

**Lalit Dangi**

Machine Learning and AI Enthusiast

GitHub:
https://github.com/lalitdangi1234-cyber

---

## Project Purpose

This project is developed for educational
and portfolio purposes to demonstrate
an end-to-end Machine Learning workflow.

Predictions should not be interpreted
as guaranteed delivery times.

---

If you find this project useful,
consider giving the repository a star.