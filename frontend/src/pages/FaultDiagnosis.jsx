import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Cpu,
  Database,
  Search,
  Wrench,
} from "lucide-react";

function FaultDiagnosis() {
  const [filename, setFilename] = useState("100_Normal_3.mat");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runDiagnosis(e) {
    e.preventDefault();

    try {
      setLoading(true);
      setError("");
      setResult(null);

      const response = await fetch(
        `/api/fault-diagnosis?filename=${encodeURIComponent(filename)}`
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

  const diagnosis =
    result?.predicted_fault ??
    result?.predicted_class ??
    result?.fault_type ??
    result?.prediction ??
    result?.class_name ??
    "Unknown";

  const probabilities =
    result?.probabilities ??
    result?.class_probabilities ??
    result?.fault_probabilities ??
    {};

  const probabilityEntries = Object.entries(probabilities)
    .filter(([, value]) => Number.isFinite(Number(value)))
    .map(([name, value]) => ({
      name: name.replaceAll("_", " "),
      value: Number(value) <= 1
        ? Number(value) * 100
        : Number(value),
    }));

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> PREDICTIVE ANALYSIS / FAULT DIAGNOSIS
      </p>

      <h1>Fault Diagnosis</h1>

      <p>
        Identify possible mechanical faults in rotating
        machinery using vibration signal analysis and
        the trained machine learning model.
      </p>

      <div className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>Diagnosis configuration</h3>
            <p>Enter a CWRU dataset filename.</p>
          </div>

          <Cpu size={20} />
        </div>

        <form className="rul-form" onSubmit={runDiagnosis}>

          <label>
            Dataset filename

            <input
              type="text"
              value={filename}
              onChange={e => setFilename(e.target.value)}
              placeholder="100_Normal_3.mat"
              required
            />
          </label>

          <button
            type="submit"
            className="primary-button"
            disabled={loading}
          >
            <Search size={16} />
            {loading ? "Diagnosing..." : "Run fault diagnosis"}
          </button>

        </form>

        {loading && (
          <div className="rul-loading">
            Analysing vibration signals...
          </div>
        )}

        {error && (
          <div className="rul-error">
            <strong>Diagnosis failed</strong>
            <p>{error}</p>
          </div>
        )}

      </div>

      {result && (

        <>

          <div className="dashboard-panel">

            <div className="panel-header">
              <div>
                <h3>Diagnosis result</h3>
                <p>Prediction returned by the trained model.</p>
              </div>

              <Wrench size={20} />
            </div>

            <div className="condition-result">

              {String(diagnosis).toLowerCase() === "normal" ? (
                <CheckCircle size={30} />
              ) : (
                <AlertTriangle size={30} />
              )}

              <div>
                <span>Predicted condition</span>
                <strong>{String(diagnosis).replaceAll("_", " ")}</strong>
              </div>

            </div>

            <div className="result-metadata">

              <div>
                <span>Dataset file</span>
                <strong>{filename}</strong>
              </div>

              <div>
                <span>Model</span>
                <strong>XGBoost</strong>
              </div>

              <div>
                <span>Analysis status</span>
                <strong>Completed</strong>
              </div>

            </div>

          </div>

          {probabilityEntries.length > 0 && (

            <div className="dashboard-panel">

              <div className="panel-header">
                <div>
                  <h3>Fault classification probabilities</h3>
                  <p>Model-reported class scores.</p>
                </div>

                <Activity size={20} />
              </div>

              <div className="probability-list">

                {probabilityEntries.map(item => (

                  <div className="probability-item" key={item.name}>

                    <div className="probability-label">
                      <strong>{item.name}</strong>
                      <span>{item.value.toFixed(2)}%</span>
                    </div>

                    <div className="probability-track">
                      <div
                        className="probability-fill"
                        style={{
                          width: `${Math.max(
                            0,
                            Math.min(100, item.value)
                          )}%`,
                        }}
                      />
                    </div>

                  </div>

                ))}

              </div>

            </div>

          )}

          <div className="rul-information">
            <AlertTriangle size={17} />
            <p>
              The result is a machine learning prediction based
              on the selected vibration dataset. It should be
              interpreted as model output, not a confirmed
              physical equipment inspection.
            </p>
          </div>

          <details className="raw-result">
            <summary>View complete API response</summary>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </details>

        </>

      )}

    </div>
  );
}

export default FaultDiagnosis;
