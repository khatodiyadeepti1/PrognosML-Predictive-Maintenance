import { useEffect, useState } from "react";

import {
  ShieldCheck,
  AlertTriangle,
  Info,
  Gauge,
  Database,
  Activity,
} from "lucide-react";

function FailureRisk() {
  const [dataset, setDataset] = useState("FD001");
  const [engine, setEngine] = useState("1");
  const [engines, setEngines] = useState([]);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Load available engines
  useEffect(() => {
    async function loadEngines() {
      try {
        setError("");
        setResult(null);
        setEngines([]);

        const response = await fetch(
          `/api/rul/${dataset}/engines`
        );

        if (!response.ok) {
          throw new Error(`Engine API error: ${response.status}`);
        }

        const data = await response.json();

        const list = Array.isArray(data)
          ? data
          : data.engines || data.data || [];

        const ids = list.map(item =>
          typeof item === "object"
            ? item.engine_id ?? item.id ?? item.unit_id
            : item
        );

        setEngines(ids);

        if (ids.length > 0) {
          setEngine(String(ids[0]));
        }
      } catch (err) {
        setError(err.message);
      }
    }

    loadEngines();
  }, [dataset]);

  // Run failure-risk prediction
  async function predictRisk(e) {
    e.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(
        `/api/failure-risk/${dataset}/predict/${engine}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || `Prediction error: ${response.status}`
        );
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  // Read prediction
  const riskLevel =
    result?.predicted_risk ??
    result?.risk_level ??
    result?.prediction ??
    result?.predicted_class ??
    result?.risk ??
    result?.class_name ??
    "Unknown";

  const probabilityObject =
    result?.probabilities ??
    result?.class_probabilities ??
    result?.risk_probabilities ??
    result?.probability ??
    {};

  const probabilities = Object.entries(probabilityObject)
    .filter(([, value]) => typeof value === "number")
    .map(([name, value]) => ({
      name,
      value: value <= 1 ? value * 100 : value,
    }));

  const normalizedRisk = String(riskLevel).toLowerCase();

  const riskType = normalizedRisk.includes("high")
    ? "high"
    : normalizedRisk.includes("medium")
    ? "medium"
    : normalizedRisk.includes("low")
    ? "low"
    : "unknown";

  const riskDescriptions = {
    low: "The model classified this engine in the low-risk category.",
    medium: "The model classified this engine in the medium-risk category.",
    high: "The model classified this engine in the high-risk category.",
    unknown: "Prediction received. Review the complete model response.",
  };

  const barColors = {
    low: "#91C8A8",
    medium: "#E9C58B",
    high: "#E5A18C",
  };

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> PREDICTIVE ANALYSIS / FAILURE RISK
      </p>

      <h1>Failure Risk Assessment</h1>

      <p>
        Assess equipment failure risk using the trained
        machine learning classification model.
      </p>

      {/* INPUT PANEL */}

      <div className="risk-workspace">

        <div className="dashboard-panel">

          <div className="panel-header">
            <div>
              <h3>Engine risk assessment</h3>
              <p>Select a dataset and engine to evaluate failure risk.</p>
            </div>

            <ShieldCheck size={21} />
          </div>

          <form className="rul-form" onSubmit={predictRisk}>

            <label>
              Dataset

              <select
                value={dataset}
                onChange={e => {
                  setDataset(e.target.value);
                  setResult(null);
                }}
              >
                {["FD001", "FD002", "FD003", "FD004"].map(item => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Engine ID

              <select
                value={engine}
                onChange={e => setEngine(e.target.value)}
              >
                {(engines.length ? engines : ["1"]).map(id => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
              </select>
            </label>

            <button
              className="primary-button"
              type="submit"
              disabled={loading}
            >
              <ShieldCheck size={16} />

              {loading ? "Assessing risk..." : "Assess failure risk"}
            </button>

          </form>

          {loading && (
            <div className="rul-loading">
              Running failure-risk classification model...
            </div>
          )}

          {error && (
            <div className="rul-error">
              <strong>Assessment error</strong>
              <p>{error}</p>
            </div>
          )}

        </div>

        {/* RESULTS */}

        {result && (

          <div className="risk-results">

            {/* RISK CLASSIFICATION */}

            <div className="dashboard-panel">

              <div className="risk-summary-heading">

                <div className={`risk-symbol ${riskType}`}>
                  {riskType === "high"
                    ? <AlertTriangle size={25} />
                    : <ShieldCheck size={25} />}
                </div>

                <div>
                  <span className="mini-result-label">
                    MODEL CLASSIFICATION
                  </span>

                  <h2>Failure risk result</h2>
                </div>

              </div>

              <div className={`risk-badge ${riskType}`}>
                {String(riskLevel).toUpperCase()}
              </div>

              <p className="result-description">
                {riskDescriptions[riskType]}
              </p>

              <div className="result-metadata">

                <div>
                  <span>Dataset</span>
                  <strong>{dataset}</strong>
                </div>

                <div>
                  <span>Engine ID</span>
                  <strong>{engine}</strong>
                </div>

                <div>
                  <span>Classification</span>
                  <strong>{String(riskLevel)}</strong>
                </div>

              </div>

            </div>

            {/* PROBABILITY BREAKDOWN */}

            <div className="dashboard-panel probability-panel">

              <div className="panel-header">

                <div>
                  <h3>Risk probability distribution</h3>
                  <p>Class probabilities returned by the model</p>
                </div>

                <Gauge size={20} />

              </div>

              {probabilities.length > 0 ? (

                <div className="probability-list">

                  {probabilities.map(item => {

                    const key = item.name.toLowerCase();

                    const color = key.includes("high")
                      ? barColors.high
                      : key.includes("medium")
                      ? barColors.medium
                      : barColors.low;

                    return (
                      <div
                        className="probability-item"
                        key={item.name}
                      >

                        <div className="probability-label">
                          <strong>{item.name}</strong>

                          <span>
                            {item.value.toFixed(2)}%
                          </span>
                        </div>

                        <div className="probability-track">

                          <div
                            className="probability-fill"
                            style={{
                              width: `${Math.min(100, Math.max(0, item.value))}%`,
                              background: color,
                            }}
                          />

                        </div>

                      </div>
                    );
                  })}

                </div>

              ) : (
                <p className="no-probabilities">
                  No probability breakdown found in the response.
                  Inspect the complete API response below.
                </p>
              )}

            </div>

            {/* RAW RESPONSE */}

            <div className="dashboard-panel">

              <div className="panel-header">
                <div>
                  <h3>Model response</h3>
                  <p>Original response returned by FastAPI</p>
                </div>

                <Database size={18} />
              </div>

              <details className="raw-result">
                <summary>View complete API response</summary>

                <pre>
                  {JSON.stringify(result, null, 2)}
                </pre>
              </details>

            </div>

          </div>
        )}

      </div>

      <div className="rul-information">
        <Info size={17} />

        <p>
          Risk categories and probabilities represent the trained
          model's classification outputs. They are not calibrated
          real-world failure probabilities.
        </p>
      </div>

    </div>
  );
}

export default FailureRisk;