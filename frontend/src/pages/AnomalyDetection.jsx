import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Database,
  RefreshCw,
  ScanSearch,
} from "lucide-react";

function AnomalyDetection() {
  const [dataset, setDataset] = useState("1st_test");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadAnomalies() {
    try {
      setLoading(true);
      setError("");
      setResult(null);

      const response = await fetch(
        `/api/anomaly/${encodeURIComponent(dataset)}`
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

  useEffect(() => {
    loadAnomalies();
  }, [dataset]);

  const entries = Array.isArray(result?.anomalies)
    ? result.anomalies
    : Array.isArray(result?.results)
    ? result.results
    : [];

  const total = result?.total_windows ?? result?.total ?? entries.length;
  const detected =
    result?.anomaly_count ??
    result?.total_anomalies ??
    entries.filter(item => item.is_anomaly || item.anomaly).length;

  const detectionRate =
    result?.anomaly_percentage ??
    result?.anomaly_rate ??
    (total > 0 ? (detected / total) * 100 : null);

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> PREDICTIVE ANALYSIS / ANOMALY DETECTION
      </p>

      <h1>Anomaly Detection</h1>

      <p>
        Identify unusual equipment behaviour and abnormal
        sensor patterns using historical vibration data.
      </p>

      <div className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>Dataset configuration</h3>
            <p>Select an IMS dataset for anomaly analysis.</p>
          </div>
          <Database size={20} />
        </div>

        <div className="rul-form">

          <label>
            Dataset

            <select
              value={dataset}
              onChange={e => setDataset(e.target.value)}
            >
              <option value="1st_test">IMS Dataset 1</option>
              <option value="2nd_test">IMS Dataset 2</option>
              <option value="3rd_test">IMS Dataset 3</option>
            </select>
          </label>

          <button
            className="primary-button"
            onClick={loadAnomalies}
            disabled={loading}
          >
            <RefreshCw size={16} />
            {loading ? "Analysing..." : "Run anomaly detection"}
          </button>

        </div>

        {loading && (
          <div className="rul-loading">
            Analysing sensor patterns...
          </div>
        )}

        {error && (
          <div className="rul-error">
            <strong>Analysis failed</strong>
            <p>{error}</p>
          </div>
        )}

      </div>

      {result && (

        <>

          <section className="metrics-grid">

            <div className="metric-card">
              <div className="metric-icon blue">
                <Database size={19} />
              </div>
              <span className="metric-label">TOTAL WINDOWS</span>
              <strong className="metric-value">{total}</strong>
              <span className="metric-note">
                Analysed sensor windows
              </span>
            </div>

            <div className="metric-card">
              <div className="metric-icon peach">
                <AlertTriangle size={19} />
              </div>
              <span className="metric-label">ANOMALIES DETECTED</span>
              <strong className="metric-value">{detected}</strong>
              <span className="metric-note">
                Flagged observations
              </span>
            </div>

            <div className="metric-card">
              <div className="metric-icon lavender">
                <Activity size={19} />
              </div>
              <span className="metric-label">DETECTION RATE</span>
              <strong className="metric-value">
                {detectionRate != null
                  ? `${Number(detectionRate).toFixed(2)}%`
                  : "—"}
              </strong>
              <span className="metric-note">
                Percentage of analysed windows
              </span>
            </div>

          </section>

          <div className="dashboard-panel">

            <div className="panel-header">
              <div>
                <h3>Detection summary</h3>
                <p>Results returned by the anomaly detection API.</p>
              </div>
              <ScanSearch size={20} />
            </div>

            <div className="condition-result">
              {Number(detected) > 0 ? (
                <AlertTriangle size={28} />
              ) : (
                <CheckCircle size={28} />
              )}

              <div>
                <span>Analysis status</span>
                <strong>
                  {Number(detected) > 0
                    ? "Anomalies flagged"
                    : "No anomalies reported"}
                </strong>
              </div>
            </div>

            <p className="result-description">
              Dataset: {dataset}
            </p>

            <details className="raw-result">
              <summary>View complete API response</summary>
              <pre>{JSON.stringify(result, null, 2)}</pre>
            </details>

          </div>

          <div className="rul-information">
            <AlertTriangle size={17} />
            <p>
              An anomaly indicates unusual sensor behaviour.
              It does not independently confirm equipment failure.
            </p>
          </div>

        </>

      )}

    </div>
  );
}

export default AnomalyDetection;