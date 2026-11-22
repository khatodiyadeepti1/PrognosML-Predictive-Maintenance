import { useState } from "react";
import {
  BrainCircuit,
  Activity,
  Database,
  BarChart3,
  Info,
  Search,
} from "lucide-react";

function Explainability() {
  const [model, setModel] = useState("rul");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadExplanation(e) {
    e.preventDefault();

    try {
      setLoading(true);
      setError("");
      setResult(null);

      const response = await fetch(
        `/api/explainability/${encodeURIComponent(model)}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || `API returned HTTP ${response.status}`
        );
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const features =
    result?.feature_importance ??
    result?.shap_values ??
    result?.features ??
    [];

  const featureList = Array.isArray(features)
    ? features.map((item, index) => ({
        name: item.feature ?? item.name ?? `Feature ${index + 1}`,
        value: Number(item.importance ?? item.shap_value ?? item.value ?? 0),
      }))
    : Object.entries(features).map(([name, value]) => ({
        name,
        value: Number(value),
      }));

  const maxValue = Math.max(
    ...featureList.map(item => Math.abs(item.value)),
    0.000001
  );

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> INTELLIGENCE / MODEL EXPLAINABILITY
      </p>

      <h1>Model Explainability</h1>

      <p>
        Understand how individual sensor features influence
        machine learning predictions using SHAP-based analysis.
      </p>

      <div className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>Explanation configuration</h3>
            <p>Select a trained model to inspect its feature contributions.</p>
          </div>

          <BrainCircuit size={21} />
        </div>

        <form className="rul-form" onSubmit={loadExplanation}>

          <label>
            Select model

            <select
              value={model}
              onChange={e => setModel(e.target.value)}
            >
              <option value="rul">Remaining Useful Life</option>
              <option value="failure-risk">Failure Risk</option>
              <option value="fault-diagnosis">Fault Diagnosis</option>
            </select>
          </label>

          <button
            className="primary-button"
            type="submit"
            disabled={loading}
          >
            <Search size={16} />
            {loading ? "Loading..." : "Explain prediction"}
          </button>

        </form>

        {loading && (
          <div className="rul-loading">
            Retrieving SHAP explanation...
          </div>
        )}

        {error && (
          <div className="rul-error">
            <strong>Explanation unavailable</strong>
            <p>{error}</p>
          </div>
        )}

      </div>

      {result && (

        <>

          <section className="metrics-grid">

            <div className="metric-card">
              <div className="metric-icon blue">
                <BrainCircuit size={19} />
              </div>

              <span className="metric-label">MODEL</span>

              <strong className="metric-value">
                {String(model).toUpperCase()}
              </strong>

              <span className="metric-note">
                Selected ML model
              </span>
            </div>

            <div className="metric-card">
              <div className="metric-icon lavender">
                <BarChart3 size={19} />
              </div>

              <span className="metric-label">FEATURES ANALYSED</span>

              <strong className="metric-value">
                {featureList.length || "—"}
              </strong>

              <span className="metric-note">
                Returned by explanation API
              </span>
            </div>

            <div className="metric-card">
              <div className="metric-icon peach">
                <Activity size={19} />
              </div>

              <span className="metric-label">METHOD</span>

              <strong className="metric-value">SHAP</strong>

              <span className="metric-note">
                Feature contribution analysis
              </span>
            </div>

          </section>

          <div className="dashboard-panel">

            <div className="panel-header">
              <div>
                <h3>Feature contribution</h3>
                <p>SHAP values returned by the backend.</p>
              </div>

              <BarChart3 size={20} />
            </div>

            {featureList.length > 0 ? (

              <div className="probability-list">

                {featureList
                  .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
                  .map((feature, index) => (

                    <div className="probability-item" key={index}>

                      <div className="probability-label">
                        <strong>{feature.name}</strong>

                        <span>
                          {feature.value.toFixed(5)}
                        </span>
                      </div>

                      <div className="probability-track">

                        <div
                          className="probability-fill"
                          style={{
                            width: `${
                              Math.abs(feature.value) / maxValue * 100
                            }%`,
                          }}
                        />

                      </div>

                    </div>

                  ))}

              </div>

            ) : (
              <p>No feature contribution values were returned.</p>
            )}

          </div>

          <div className="rul-information">
            <Info size={17} />

            <p>
              SHAP values explain how features contribute to a
              model prediction. Positive and negative values
              indicate different directions of contribution;
              their interpretation depends on the model output.
            </p>
          </div>

          <details className="raw-result">
            <summary>View complete SHAP API response</summary>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </details>

        </>

      )}

    </div>
  );
}

export default Explainability;