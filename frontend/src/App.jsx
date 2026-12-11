import { useState, useEffect } from "react";
import "./App.css";

const API_URL = (
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const PUBLIC_URL = import.meta.env.BASE_URL;
const MODEL_VERSION = "3.0";

const DEFAULT_DISCLAIMER =
  "Predictions are generated using a model trained on synthetic data. Real-world accuracy has not been established.";

const DEFAULT_FORM = {
  delivery_person_age: 28,
  delivery_person_rating: 4.7,
  distance_km: 7.5,
  restaurant_preparation_time_min: 18,
  traffic_level: "High",
  weather: "Clear",
  vehicle_type: "Motorcycle",
  order_hour: 19,
  is_weekend: 1,
  is_festival: 0,
  multiple_deliveries: 0,
};

const SAMPLE_FORM = {
  delivery_person_age: 30,
  delivery_person_rating: 3.7,
  distance_km: 2.42,
  restaurant_preparation_time_min: 15,
  traffic_level: "Medium",
  weather: "Rainy",
  vehicle_type: "Motorcycle",
  order_hour: 16,
  is_weekend: 0,
  is_festival: 0,
  multiple_deliveries: 0,
};

const FIELDS = [
  {
    name: "delivery_person_age",
    label: "Delivery Person Age",
    type: "number",
    min: 18,
    max: 70,
    step: 1,
    hint: "Age in years",
  },
  {
    name: "delivery_person_rating",
    label: "Delivery Person Rating",
    type: "number",
    min: 1,
    max: 5,
    step: 0.1,
    hint: "Rating between 1 and 5",
  },
  {
    name: "distance_km",
    label: "Delivery Distance",
    type: "number",
    min: 0.01,
    step: 0.01,
    hint: "Distance in kilometers",
  },
  {
    name: "restaurant_preparation_time_min",
    label: "Restaurant Preparation Time",
    type: "number",
    min: 0,
    step: 1,
    hint: "Preparation time in minutes",
  },
  {
    name: "traffic_level",
    label: "Traffic Level",
    options: ["Low", "Medium", "High", "Jam"],
  },
  {
    name: "weather",
    label: "Weather Condition",
    options: ["Clear", "Cloudy", "Foggy", "Rainy"],
  },
  {
    name: "vehicle_type",
    label: "Vehicle Type",
    options: ["Bicycle", "Motorcycle", "Scooter"],
  },
  {
    name: "order_hour",
    label: "Order Hour",
    type: "number",
    min: 0,
    max: 23,
    step: 1,
    hint: "24-hour format",
  },
  {
    name: "is_weekend",
    label: "Weekend",
    binary: true,
  },
  {
    name: "is_festival",
    label: "Festival",
    binary: true,
  },
  {
    name: "multiple_deliveries",
    label: "Multiple Deliveries",
    binary: true,
  },
];

const formatNumber = (value, digits = 2) =>
  Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";

const formatUnit = (value, unit, digits = 2) =>
  Number.isFinite(value)
    ? `${value.toFixed(digits)}${unit ? ` ${unit}` : ""}`
    : "—";

const formatPercent = (value, digits = 2) =>
  Number.isFinite(value)
    ? `${value.toFixed(digits)}%`
    : "—";

const formatCount = (value) =>
  Number.isFinite(value)
    ? value.toLocaleString("en-US")
    : "—";

const clampPercent = (value) =>
  Number.isFinite(value)
    ? Math.min(100, Math.max(0, value))
    : 0;

function MetricCard({ label, value, detail }) {
  return (
    <article className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  );
}

function ProgressItem({
  label,
  value,
  width,
  detail,
}) {
  return (
    <div className="analysis-item">
      <div className="analysis-label">
        <span>{label}</span>
        <strong>{value}</strong>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clampPercent(width)}
      >
        <div
          className="progress-fill"
          style={{
            width: `${clampPercent(width)}%`,
          }}
        />
      </div>

      {detail && (
        <small className="muted">
          {detail}
        </small>
      )}
    </div>
  );
}

function App() {
  const [formData, setFormData] = useState({
    ...DEFAULT_FORM,
  });

  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [health, setHealth] = useState("checking");
  const [config, setConfig] = useState(null);
  const [performance, setPerformance] = useState(null);
  const [report, setReport] = useState(null);

  const [reportError, setReportError] = useState("");
  const [metadataError, setMetadataError] = useState("");

  const [activeGraph, setActiveGraph] = useState(null);
  const [graphFilter, setGraphFilter] = useState("All");

  // ========================================
  // Backend and evaluation report
  // ========================================

  useEffect(() => {
    let cancelled = false;

    async function getJson(url) {
      const response = await fetch(url, {
        signal: AbortSignal.timeout(10000),
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      return response.json();
    }

    async function checkHealth() {
      try {
        const data = await getJson(
          `${API_URL}/health`
        );

        if (cancelled) return;

        const validBackend =
          data.status === "healthy" &&
          data.model_loaded === true &&
          data.model_version === MODEL_VERSION &&
          data.dataset_type === "Synthetic";

        setHealth(
          validBackend ? "online" : "offline"
        );
      } catch {
        if (!cancelled) {
          setHealth("offline");
        }
      }
    }

    async function loadMetadata() {
      try {
        const [configData, performanceData] =
          await Promise.all([
            getJson(`${API_URL}/api/config`),
            getJson(
              `${API_URL}/api/model-performance`
            ),
          ]);

        if (cancelled) return;

        if (
          configData.model_version !== MODEL_VERSION ||
          configData.dataset_type !== "Synthetic" ||
          performanceData.version !== MODEL_VERSION ||
          performanceData.dataset_type !== "Synthetic"
        ) {
          throw new Error(
            "Backend model version does not match V3.0."
          );
        }

        setConfig(configData);
        setPerformance(performanceData);
        setMetadataError("");
      } catch {
        if (!cancelled) {
          setConfig(null);
          setPerformance(null);

          setMetadataError(
            "Live V3.0 model information is unavailable. Static evaluation data will be used when available."
          );
        }
      }
    }

    async function loadReport() {
      try {
        const data = await getJson(
          `${PUBLIC_URL}reports_v3/model_evaluation.json`
        );

        if (cancelled) return;

        if (
          data.version !== MODEL_VERSION ||
          data.dataset_type !== "Synthetic"
        ) {
          throw new Error(
            "Invalid V3.0 evaluation report."
          );
        }

        setReport(data);
        setReportError("");
      } catch {
        if (!cancelled) {
          setReport(null);

          setReportError(
            "V3.0 evaluation report unavailable. Run scripts/generate_reports_v3.py."
          );
        }
      }
    }

    checkHealth();
    loadMetadata();
    loadReport();

    const timer = setInterval(() => {
      checkHealth();
      loadMetadata();
    }, 30000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  // ========================================
  // Expanded graph keyboard controls
  // ========================================

  useEffect(() => {
    if (!activeGraph) return;

    function handleEscape(event) {
      if (event.key === "Escape") {
        setActiveGraph(null);
      }
    }

    const previousOverflow =
      document.body.style.overflow;

    document.body.style.overflow = "hidden";

    window.addEventListener(
      "keydown",
      handleEscape
    );

    return () => {
      window.removeEventListener(
        "keydown",
        handleEscape
      );

      document.body.style.overflow =
        previousOverflow;
    };
  }, [activeGraph]);

  // ========================================
  // Dynamic model information
  // ========================================

  const metrics =
    config?.evaluation ||
    performance?.metrics ||
    report?.metrics ||
    {};

  const dataset =
    config?.dataset ||
    report?.dataset ||
    {};

  const comparison =
    report?.initial_model_comparison ||
    performance?.initial_model_comparison ||
    [];

  const tunedComparison =
    report?.tuned_model_comparison ||
    performance?.tuned_model_comparison ||
    [];

  const errorAnalysis =
    config?.error_analysis ||
    report?.error_analysis ||
    performance?.error_analysis ||
    {};

  const featureImportance =
    report?.feature_importance || [];

  const hyperparameters =
    report?.hyperparameters ||
    performance?.hyperparameters ||
    {};

  const modelName =
    config?.model ||
    report?.selected_model ||
    performance?.selected_model ||
    "Tuned Gradient Boosting Regressor";

  const limitations =
    report?.limitations ||
    config?.limitations ||
    performance?.limitations ||
    [
      "Evaluation is based on synthetic data.",
      "The simulation assumptions are not externally validated.",
      "Real-world prediction accuracy is not established.",
      "Extreme delivery times may produce larger errors.",
      "Test-set feature importance is descriptive only.",
      "The final test set must not be used for further tuning.",
    ];

  const graphs = report?.graphs || [];

  const evaluationGraphCount = graphs.filter(
    (graph) =>
      graph.category === "Model Evaluation"
  ).length;

  const edaGraphCount = graphs.filter(
    (graph) =>
      graph.category === "Exploratory Data Analysis"
  ).length;

  const filteredGraphs = graphs.filter(
    (graph) =>
      graphFilter === "All" ||
      graph.category === graphFilter
  );

  const graphCategories = [
    ["All", `All (${graphs.length})`],
    [
      "Model Evaluation",
      `Model Evaluation (${evaluationGraphCount})`,
    ],
    [
      "Exploratory Data Analysis",
      `EDA (${edaGraphCount})`,
    ],
  ];

  const maximumImportance = Math.max(
    0.0001,
    ...featureImportance.map(
      (item) =>
        Number.isFinite(item.Importance)
          ? item.Importance
          : 0
    )
  );

  // ========================================
  // Prediction form
  // ========================================

  function handleChange(event, field) {
    const value = event.target.value;

    const numeric =
      field.type === "number" || field.binary;

    setFormData((previous) => ({
      ...previous,
      [field.name]:
        numeric && value !== ""
          ? Number(value)
          : value,
    }));

    setPrediction(null);
    setError("");
  }

  function loadForm(values) {
    setFormData({ ...values });
    setPrediction(null);
    setError("");
  }

  async function handleSubmit(event) {
    event.preventDefault();

    if (loading) return;

    setLoading(true);
    setPrediction(null);
    setError("");

    try {
      const invalidField = FIELDS.find(
        (field) =>
          (field.type === "number" || field.binary) &&
          !Number.isFinite(formData[field.name])
      );

      if (invalidField) {
        throw new Error(
          `Please enter a valid value for ${invalidField.label}.`
        );
      }

      const response = await fetch(
        `${API_URL}/predict`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(formData),
          signal: AbortSignal.timeout(30000),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        if (Array.isArray(result.detail)) {
          const message = result.detail
            .map((item) => {
              const field =
                item.loc?.slice(1).join(".") ||
                "Input";

              return `${field}: ${item.msg}`;
            })
            .join("; ");

          throw new Error(message);
        }

        throw new Error(
          typeof result.detail === "string"
            ? result.detail
            : "Prediction request failed."
        );
      }

      if (
        result.model_version !== MODEL_VERSION ||
        result.dataset_type !== "Synthetic"
      ) {
        setHealth("offline");

        throw new Error(
          "The prediction was returned by an incompatible backend. Please start the V3.0 API."
        );
      }

      if (
        !Number.isFinite(
          result.predicted_delivery_time_min
        ) ||
        result.predicted_delivery_time_min <= 0
      ) {
        throw new Error(
          "The server returned an invalid prediction."
        );
      }

      setPrediction(result);
      setHealth("online");
    } catch (err) {
      if (
        err.name === "TimeoutError" ||
        err.name === "AbortError"
      ) {
        setError(
          "Request timed out. Please try again."
        );
      } else if (err instanceof TypeError) {
        setHealth("offline");

        setError(
          "Cannot connect to the backend. Check the server and API URL."
        );
      } else {
        setError(
          err.message || "Prediction failed."
        );
      }
    } finally {
      setLoading(false);
    }
  }

  function graphUrl(graph) {
    return `${PUBLIC_URL}reports_v3/${graph.filename}`;
  }

  // ========================================
  // Dashboard
  // ========================================

  return (
    <div className="dashboard">
      {/* Navigation */}

      <nav className="navbar">
        <div className="brand">
          <div className="brand-icon">FD</div>

          <div>
            <strong>Food Delivery</strong>
            <small>ML Prediction System</small>
          </div>
        </div>

        <div className="nav-links">
          <a href="#predict">Predict</a>
          <a href="#performance">Performance</a>
          <a href="#analytics">Analytics</a>
          <a href="#about">About</a>
        </div>

        <div
          className={`status ${health}`}
          role="status"
        >
          <span className="status-dot" />

          {health === "online"
            ? "API Online"
            : health === "checking"
              ? "Checking API"
              : "API Offline"}
        </div>
      </nav>

      <main className="main-content">
        {/* Hero */}

        <header className="hero">
          <div>
            <span className="eyebrow">
              MACHINE LEARNING PROJECT · V3.0
            </span>

            <h1>
              Food Delivery
              <br />
              <span>Time Prediction</span>
            </h1>

            <p>
              Estimate food delivery time using
              machine learning, delivery conditions,
              traffic, weather and order information.
            </p>

            <div className="hero-tags">
              <span>Python</span>
              <span>Scikit-learn</span>
              <span>FastAPI</span>
              <span>React</span>
              <span>Synthetic Dataset</span>
            </div>
          </div>

          <div className="hero-model">
            <small>SELECTED MODEL</small>

            <h2>{modelName}</h2>

            <p>Supervised Machine Learning</p>

            <p>
              Regression · 11 input features
            </p>

            <p>
              Synthetic data evaluation
            </p>

            <a
              href={`${API_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="outline-link"
            >
              API Documentation
            </a>
          </div>
        </header>

        {/* Main Metrics */}

        <section
          className="metrics-grid"
          aria-label="Model evaluation metrics"
        >
          <MetricCard
            label="Test R² Score"
            value={formatNumber(
              metrics.test_r2,
              4
            )}
            detail="Coefficient of determination"
          />

          <MetricCard
            label="Mean Absolute Error"
            value={formatUnit(
              metrics.test_mae,
              "min",
              3
            )}
            detail="Average absolute prediction error"
          />

          <MetricCard
            label="Root Mean Squared Error"
            value={formatUnit(
              metrics.test_rmse,
              "min",
              3
            )}
            detail="Synthetic test dataset evaluation"
          />

          <MetricCard
            label="Baseline Improvement"
            value={formatPercent(
              metrics.baseline_improvement_pct
            )}
            detail="Reduction in test MAE"
          />
        </section>

        {metadataError && (
          <p className="notice" role="status">
            {metadataError}
          </p>
        )}

        {/* Prediction */}

        <section
          id="predict"
          className="section"
        >
          <div className="section-heading">
            <span className="eyebrow">
              01 / PREDICTION
            </span>

            <h2>Delivery Time Estimator</h2>

            <p>
              Enter the delivery details to generate
              a model-based estimate using a model
              trained on synthetic data.
            </p>
          </div>

          <div className="prediction-layout">
            <div className="panel">
              <form onSubmit={handleSubmit}>
                <fieldset disabled={loading}>
                  <div className="form-grid">
                    {FIELDS.map((field) => (
                      <div
                        className="form-group"
                        key={field.name}
                      >
                        <label htmlFor={field.name}>
                          {field.label}
                        </label>

                        {field.binary ? (
                          <select
                            id={field.name}
                            name={field.name}
                            value={
                              formData[field.name]
                            }
                            onChange={(event) =>
                              handleChange(
                                event,
                                field
                              )
                            }
                          >
                            <option value={0}>
                              No
                            </option>

                            <option value={1}>
                              Yes
                            </option>
                          </select>
                        ) : field.options ? (
                          <select
                            id={field.name}
                            name={field.name}
                            value={
                              formData[field.name]
                            }
                            onChange={(event) =>
                              handleChange(
                                event,
                                field
                              )
                            }
                          >
                            {field.options.map(
                              (option) => (
                                <option
                                  key={option}
                                  value={option}
                                >
                                  {option}
                                </option>
                              )
                            )}
                          </select>
                        ) : (
                          <input
                            id={field.name}
                            name={field.name}
                            type={field.type}
                            min={field.min}
                            max={field.max}
                            step={field.step}
                            value={
                              formData[field.name]
                            }
                            onChange={(event) =>
                              handleChange(
                                event,
                                field
                              )
                            }
                            required
                          />
                        )}

                        {field.hint && (
                          <small>
                            {field.hint}
                          </small>
                        )}
                      </div>
                    ))}
                  </div>

                  <div className="form-actions">
                    <button
                      type="submit"
                      className="primary-button"
                      disabled={loading}
                    >
                      {loading
                        ? "Predicting..."
                        : "Predict Delivery Time"}
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={() =>
                        loadForm(SAMPLE_FORM)
                      }
                    >
                      Load Sample
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={() =>
                        loadForm(DEFAULT_FORM)
                      }
                    >
                      Reset
                    </button>
                  </div>
                </fieldset>
              </form>

              {error && (
                <div
                  className="error-box"
                  role="alert"
                >
                  {error}
                </div>
              )}
            </div>

            {/* Prediction Result */}

            <aside className="panel result-panel">
              <span className="eyebrow">
                PREDICTION RESULT
              </span>

              <div className="result-icon">
                ETA
              </div>

              <h3>Estimated Delivery Time</h3>

              <div
                className="prediction-value"
                aria-live="polite"
              >
                {loading
                  ? "..."
                  : prediction
                    ? formatNumber(
                      prediction.predicted_delivery_time_min,
                      1
                    )
                    : "—"}
              </div>

              <span className="prediction-unit">
                Minutes
              </span>

              <div className="result-divider" />

              <div className="detail-row">
                <span>Distance</span>

                <strong>
                  {formData.distance_km} km
                </strong>
              </div>

              <div className="detail-row">
                <span>Traffic</span>

                <strong>
                  {formData.traffic_level}
                </strong>
              </div>

              <div className="detail-row">
                <span>Weather</span>

                <strong>
                  {formData.weather}
                </strong>
              </div>

              <div className="detail-row">
                <span>Vehicle</span>

                <strong>
                  {formData.vehicle_type}
                </strong>
              </div>

              <div className="detail-row">
                <span>Model version</span>

                <strong>
                  {prediction?.model_version ||
                    config?.model_version ||
                    MODEL_VERSION}
                </strong>
              </div>

              <div className="detail-row">
                <span>Dataset type</span>

                <strong>
                  {prediction?.dataset_type ||
                    config?.dataset_type ||
                    "Synthetic"}
                </strong>
              </div>

              {prediction?.warnings?.length > 0 && (
                <div className="warning-box">
                  <strong>
                    Input range warnings
                  </strong>

                  <ul>
                    {prediction.warnings.map(
                      (warning, index) => (
                        <li key={index}>
                          {warning}
                        </li>
                      )
                    )}
                  </ul>
                </div>
              )}

              <p className="muted result-note">
                {prediction?.disclaimer ||
                  DEFAULT_DISCLAIMER}
              </p>
            </aside>
          </div>
        </section>

        {/* Model Performance */}

        <section
          id="performance"
          className="section"
        >
          <div className="section-heading">
            <span className="eyebrow">
              02 / MODEL EVALUATION
            </span>

            <h2>Model Performance</h2>

            <p>
              Evaluation results from 1,500 reserved
              synthetic test records.
            </p>
          </div>

          {/* Dataset Statistics */}

          <div className="dataset-grid">
            {[
              [
                "Total Records",
                dataset.total_records,
                "Synthetic dataset",
              ],
              [
                "Training Records",
                dataset.training_records,
                "70% of dataset",
              ],
              [
                "Validation Records",
                dataset.validation_records,
                "15% of dataset",
              ],
              [
                "Testing Records",
                dataset.testing_records,
                "15% of dataset",
              ],
              [
                "Final Training Records",
                dataset.final_training_records,
                "Training + validation",
              ],
              [
                "Input Features",
                dataset.input_features,
                "Regression features",
              ],
              [
                "Random Seed",
                dataset.random_seed,
                "Reproducible simulation",
              ],
              [
                "Total Graphs",
                report?.graphs?.length ??
                config?.total_graphs,
                "EDA and model evaluation",
              ],
            ].map(([label, value, detail]) => (
              <MetricCard
                key={label}
                label={label}
                value={formatCount(value)}
                detail={detail}
              />
            ))}
          </div>

          {/* Dataset Distribution */}

          <div className="panel comparison-panel">
            <h3>Dataset Distribution</h3>

            <div
              className="split-bar"
              role="img"
              aria-label="Training 70%, validation 15%, testing 15%"
            >
              <div className="split-train">
                70%
              </div>

              <div className="split-validation">
                15%
              </div>

              <div className="split-test">
                15%
              </div>
            </div>

            <div className="split-legend">
              <span>Training: 7,000</span>
              <span>Validation: 1,500</span>
              <span>Testing: 1,500</span>
            </div>

            <p className="muted">
              The final selected model was trained
              on 8,500 records using training and
              validation data. The remaining 1,500
              records were reserved for final testing.
            </p>
          </div>

          {/* Initial Algorithm Comparison */}

          <div className="panel comparison-panel">
            <h3>Initial Algorithm Comparison</h3>

            <p className="muted">
              Comparison of nine initial models on
              the validation dataset. Lower MAE
              indicates better performance.
            </p>

            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Algorithm</th>
                    <th>Validation MAE</th>
                    <th>Validation RMSE</th>
                    <th>Validation R²</th>
                    <th>CV MAE</th>
                    <th>R² Gap</th>
                  </tr>
                </thead>

                <tbody>
                  {comparison.map((item) => (
                    <tr key={item.Model}>
                      <td>
                        {item.Model}
                      </td>

                      <td>
                        {formatNumber(
                          item.Validation_MAE,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.Validation_RMSE,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.Validation_R2,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.CV_MAE,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.R2_Gap,
                          4
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {!comparison.length && (
                <p className="muted">
                  Initial model comparison
                  unavailable.
                </p>
              )}
            </div>
          </div>

          {/* Hyperparameter Tuning Results */}

          <div className="panel comparison-panel">
            <h3>Hyperparameter Tuning Results</h3>

            <p className="muted">
              Top three models optimized using
              RandomizedSearchCV with five-fold
              cross-validation. The final model
              was selected using the lowest
              validation MAE.
            </p>

            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Algorithm</th>
                    <th>Initial MAE</th>
                    <th>Tuned MAE</th>
                    <th>Improvement</th>
                    <th>Validation R²</th>
                    <th>CV MAE</th>
                  </tr>
                </thead>

                <tbody>
                  {tunedComparison.map((item) => (
                    <tr key={item.Model}>
                      <td>
                        {item.Model}

                        {item.Model ===
                          "Gradient Boosting" && (
                            <span className="selected-tag">
                              Selected
                            </span>
                          )}
                      </td>

                      <td>
                        {formatNumber(
                          item.Initial_Validation_MAE,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.Validation_MAE,
                          4
                        )}
                      </td>

                      <td>
                        {formatPercent(
                          item.Tuning_Improvement_Pct
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.Validation_R2,
                          4
                        )}
                      </td>

                      <td>
                        {formatNumber(
                          item.CV_MAE,
                          4
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {!tunedComparison.length && (
                <p className="muted">
                  Tuning results unavailable.
                </p>
              )}
            </div>
          </div>

          {/* Prediction Error Analysis */}

          <div className="panel comparison-panel">
            <h3>Prediction Error Analysis</h3>

            <p className="muted">
              Prediction error tolerance evaluated
              on 1,500 synthetic test records.
            </p>

            {[
              [
                "Within ±5 minutes",
                errorAnalysis.within_5_minutes_pct,
              ],
              [
                "Within ±10 minutes",
                errorAnalysis.within_10_minutes_pct,
              ],
              [
                "Within ±15 minutes",
                errorAnalysis.within_15_minutes_pct,
              ],
            ].map(([label, value]) => (
              <ProgressItem
                key={label}
                label={label}
                value={formatPercent(value)}
                width={value}
              />
            ))}
          </div>

          {/* Detailed Error Metrics */}

          <div className="dataset-grid">
            {[
              [
                "Test MAPE",
                metrics.test_mape_pct,
                "%",
              ],
              [
                "Median Absolute Error",
                errorAnalysis.median_absolute_error,
                "min",
              ],
              [
                "90th Percentile Error",
                errorAnalysis.p90_absolute_error,
                "min",
              ],
              [
                "95th Percentile Error",
                errorAnalysis.p95_absolute_error,
                "min",
              ],
              [
                "Maximum Absolute Error",
                errorAnalysis.maximum_absolute_error,
                "min",
              ],
              [
                "Mean Residual",
                errorAnalysis.mean_residual,
                "min",
              ],
              [
                "Non-Positive Predictions",
                errorAnalysis.non_positive_predictions,
                "",
              ],
              [
                "Baseline MAE",
                metrics.baseline_mae,
                "min",
              ],
            ].map(([label, value, unit]) => (
              <MetricCard
                key={label}
                label={label}
                value={
                  unit === "%"
                    ? formatPercent(value)
                    : formatUnit(
                      value,
                      unit,
                      unit === "" ? 0 : 2
                    )
                }
                detail="Synthetic test evaluation"
              />
            ))}
          </div>

          {/* Feature Importance */}

          <div className="panel comparison-panel">
            <h3>Permutation Feature Importance</h3>

            <p className="muted">
              Feature importance measured by the
              increase in Mean Absolute Error after
              randomly shuffling each feature on
              the synthetic test dataset. Higher
              values indicate greater model
              dependence.
            </p>

            {featureImportance.map((item) => (
              <ProgressItem
                key={item.Feature}
                label={item.Feature.replaceAll(
                  "_",
                  " "
                )}
                value={formatNumber(
                  item.Importance,
                  4
                )}
                width={
                  (item.Importance /
                    maximumImportance) *
                  100
                }
                detail={`Standard deviation: ${formatNumber(
                  item.Importance_STD,
                  4
                )}`}
              />
            ))}

            {!featureImportance.length && (
              <p className="muted">
                Feature importance data unavailable.
              </p>
            )}

            <p className="muted">
              These scores describe model behavior
              on synthetic test data and do not
              establish real-world causality.
            </p>
          </div>

          {/* Selected Model Hyperparameters */}

          <div className="panel comparison-panel">
            <h3>Selected Model Hyperparameters</h3>

            <p className="muted">
              Optimized parameters selected using
              RandomizedSearchCV with five-fold
              cross-validation. The final model
              was selected based on validation MAE.
            </p>

            <div className="dataset-grid">
              <MetricCard
                label="Number of Estimators"
                value={
                  hyperparameters.n_estimators ??
                  "—"
                }
                detail="Boosting stages"
              />

              <MetricCard
                label="Learning Rate"
                value={
                  hyperparameters.learning_rate ??
                  "—"
                }
                detail="Contribution of each tree"
              />

              <MetricCard
                label="Maximum Depth"
                value={
                  hyperparameters.max_depth ??
                  "—"
                }
                detail="Maximum tree depth"
              />

              <MetricCard
                label="Subsample"
                value={formatPercent(
                  hyperparameters.subsample * 100,
                  0
                )}
                detail="Training sample fraction"
              />
            </div>

            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Hyperparameter</th>
                    <th>Selected Value</th>
                  </tr>
                </thead>

                <tbody>
                  {Object.entries(
                    hyperparameters
                  ).map(([key, value]) => (
                    <tr key={key}>
                      <td>{key}</td>

                      <td>
                        {String(value)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {!Object.keys(hyperparameters)
                .length && (
                  <p className="muted">
                    Hyperparameter information
                    unavailable.
                  </p>
                )}
            </div>

            <p className="muted">
              Hyperparameters were finalized before
              evaluating the model on the reserved
              synthetic test dataset.
            </p>
          </div>

          {/* Generalization Analysis */}

          <div className="dataset-grid">
            <MetricCard
              label="Training R²"
              value={formatNumber(
                metrics.train_r2,
                4
              )}
              detail="Final development set performance"
            />

            <MetricCard
              label="Testing R²"
              value={formatNumber(
                metrics.test_r2,
                4
              )}
              detail="Reserved synthetic test performance"
            />

            <MetricCard
              label="R² Generalization Gap"
              value={formatNumber(
                metrics.r2_gap,
                4
              )}
              detail="Training minus testing R²"
            />

            <MetricCard
              label="Within 5 Minutes"
              value={formatPercent(
                errorAnalysis.within_5_minutes_pct
              )}
              detail="Test predictions within ±5 min"
            />
          </div>
        </section>

        {/* Evaluation Graphs */}

        <section
          id="analytics"
          className="section"
        >
          <div className="section-heading">
            <span className="eyebrow">
              03 / DATA ANALYTICS
            </span>

            <h2>Machine Learning Evaluation</h2>

            <p>
              Dataset exploration, prediction errors,
              feature importance and model comparison.
            </p>
          </div>

          {reportError && (
            <div
              className="warning-box"
              role="alert"
            >
              {reportError}
            </div>
          )}

          {/* Single Graph Filter Section */}

          <div className="graph-filters">
            {graphCategories.map(
              ([category, label]) => (
                <button
                  key={category}
                  type="button"
                  className={
                    graphFilter === category
                      ? "filter-button active"
                      : "filter-button"
                  }
                  aria-pressed={
                    graphFilter === category
                  }
                  onClick={() =>
                    setGraphFilter(category)
                  }
                >
                  {label}
                </button>
              )
            )}
          </div>

          <p
            className="muted"
            aria-live="polite"
          >
            Showing {filteredGraphs.length} graphs
          </p>

          {/* Graph Cards */}

          <div className="graphs-grid">
            {filteredGraphs.map((graph) => (
              <article
                className="graph-card"
                key={graph.filename}
              >
                <div className="graph-heading">
                  <span>
                    {String(
                      graphs.indexOf(graph) + 1
                    ).padStart(2, "0")}
                  </span>

                  <h3>
                    {graph.title}
                  </h3>
                </div>

                <p className="muted">
                  {graph.category}
                </p>

                <button
                  type="button"
                  className="graph-button"
                  onClick={() =>
                    setActiveGraph(graph)
                  }
                  aria-label={`Expand ${graph.title}`}
                >
                  <img
                    src={graphUrl(graph)}
                    alt={graph.title}
                    loading="lazy"
                  />
                </button>

                <button
                  type="button"
                  className="view-graph"
                  onClick={() =>
                    setActiveGraph(graph)
                  }
                >
                  View Full Graph
                </button>
              </article>
            ))}
          </div>

          {!filteredGraphs.length &&
            !reportError && (
              <p className="muted">
                No graphs are currently available
                for this category.
              </p>
            )}
        </section>

        {/* About and Limitations */}

        <section
          id="about"
          className="section"
        >
          <div className="section-heading">
            <span className="eyebrow">
              04 / PROJECT INFORMATION
            </span>

            <h2>About the Project</h2>
          </div>

          {/* Dataset Transparency */}

          <div className="panel synthetic-disclaimer">
            <span className="eyebrow">
              DATASET TRANSPARENCY
            </span>

            <h3>
              Synthetic Dataset & Model Limitations
            </h3>

            <p>
              Food Delivery Time Prediction V3.0
              uses a reproducible synthetic dataset
              generated through a project-owned
              Python simulation.
            </p>

            <div className="dataset-grid">
              <MetricCard
                label="Dataset Type"
                value="Synthetic"
                detail="Project-owned simulation"
              />

              <MetricCard
                label="Total Records"
                value={formatCount(
                  dataset.total_records
                )}
                detail="Generated delivery records"
              />

              <MetricCard
                label="Random Seed"
                value={
                  dataset.random_seed ?? "—"
                }
                detail="Reproducible generation"
              />

              <MetricCard
                label="Real-World Validation"
                value="Not Validated"
                detail="Real-world accuracy not established"
              />
            </div>

            <h3>Important Limitations</h3>

            <ul className="limitations-list">
              <li>
                No real customer or delivery
                records are used.
              </li>

              <li>
                Delivery conditions are generated
                using predefined simulation
                assumptions.
              </li>

              <li>
                Model evaluation metrics represent
                performance on synthetic test
                data only.
              </li>

              <li>
                Real-world prediction accuracy
                has not been established.
              </li>

              <li>
                Predictions are educational
                estimates and should not be
                treated as guaranteed delivery times.
              </li>
            </ul>

            <p className="muted">
              This project demonstrates an end-to-end
              machine learning workflow, including
              dataset generation, exploratory data
              analysis, model training, hyperparameter
              tuning, evaluation, REST API development
              and React dashboard integration.
            </p>
          </div>

          {/* Machine Learning Workflow */}

          <div className="about-grid">
            <article className="panel">
              <h3>Machine Learning Workflow</h3>

              <div className="workflow">
                {[
                  "Synthetic Dataset Generation",
                  "Dataset Auditing",
                  "Exploratory Data Analysis",
                  "Feature Preprocessing",
                  "Train-Validation-Test Split",
                  "Model Training and Comparison",
                  "Hyperparameter Tuning",
                  "Final Model Evaluation",
                  "FastAPI Prediction API",
                  "Automated API Testing",
                  "React Dashboard",
                ].map((step, index) => (
                  <div
                    className="workflow-step"
                    key={step}
                  >
                    <span>
                      {index + 1}
                    </span>

                    {step}
                  </div>
                ))}
              </div>
            </article>

            {/* Model Limitations */}

            <article className="panel">
              <h3>Model Limitations</h3>

              <ul className="limitations">
                {limitations.map(
                  (item, index) => (
                    <li key={index}>
                      {item}
                    </li>
                  )
                )}

                <li>
                  R² is a regression metric,
                  not a classification accuracy
                  percentage.
                </li>

                <li>
                  Validation MAE was used for
                  model selection. The reserved
                  synthetic test set was used
                  for final evaluation.
                </li>

                <li>
                  Real-world deployment would
                  require independent validation
                  using representative delivery data.
                </li>
              </ul>
            </article>
          </div>
        </section>
      </main>

      {/* Footer */}

      <footer className="footer">
        <strong>
          Food Delivery Time Prediction
        </strong>

        <p>
          End-to-End Machine Learning Project · V3.0
        </p>

        <p>
          Reproducible Synthetic Dataset ·
          Educational Machine Learning Project
        </p>

        <div className="footer-links">
          <a
            href="https://github.com/lalitdangi1234-cyber/Food-Delivery-Time-Prediction"
            target="_blank"
            rel="noreferrer"
          >
            GitHub Repository
          </a>

          <a
            href={`${API_URL}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            API Documentation
          </a>
        </div>

        <small>
          Built with Python, Scikit-learn,
          FastAPI and React.
        </small>
      </footer>

      {/* Expanded Graph Modal */}

      {activeGraph && (
        <div
          className="modal-overlay"
          onClick={() =>
            setActiveGraph(null)
          }
        >
          <div
            className="graph-modal"
            role="dialog"
            aria-modal="true"
            aria-label={activeGraph.title}
            onClick={(event) =>
              event.stopPropagation()
            }
          >
            <div className="modal-header">
              <h3>
                {activeGraph.title}
              </h3>

              <button
                type="button"
                autoFocus
                className="secondary-button"
                onClick={() =>
                  setActiveGraph(null)
                }
              >
                Close
              </button>
            </div>

            <img
              src={graphUrl(activeGraph)}
              alt={activeGraph.title}
            />

            <a
              className="outline-link"
              href={graphUrl(activeGraph)}
              download={activeGraph.filename}
            >
              Download Graph
            </a>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;