import { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import {
  TrendingUp,
  Activity,
  AlertTriangle,
  CheckCircle,
  Database,
} from "lucide-react";

function DegradationForecast() {
  const [dataset, setDataset] = useState("1st_test");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadForecast() {
    try {
      setLoading(true);
      setError("");
      setResult(null);

      const response = await fetch(
        `/api/degradation/${encodeURIComponent(dataset)}`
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
    loadForecast();
  }, [dataset]);

  const currentRMS =
    result?.current_rms ?? result?.currentRMS;

  const baseline =
    result?.baseline_rms ?? result?.baseline;

  const warning =
    result?.warning_threshold ?? result?.warning;

  const critical =
    result?.critical_threshold ?? result?.critical;

  const forecast =
    result?.forecast ??
    result?.predictions ??
    result?.forecast_values ??
    [];

  const condition =
    result?.condition ?? result?.status ?? "Unknown";

  const chartData = Array.isArray(forecast)
    ? forecast.map((value, index) => ({
        cycle: index + 1,
        rms: Number(
          typeof value === "object"
            ? value.rms ?? value.value ?? value.predicted_rms
            : value
        ),
      })).filter(item => Number.isFinite(item.rms))
    : [];

  const isCritical = String(condition).toLowerCase() === "critical";
  const isWarning = String(condition).toLowerCase() === "warning";

  return (
    <div className="module-page degradation-page">

      <p className="eyebrow">
        <span /> PREDICTIVE ANALYSIS / DEGRADATION
      </p>

      <h1>Degradation Forecasting</h1>

      <p>
        Monitor equipment degradation and estimate future
        condition using historical sensor measurements.
      </p>

      <div className="dashboard-panel degradation-controls">

        <div className="panel-header">
          <div>
            <h3>Forecast configuration</h3>
            <p>Select an IMS dataset to analyse degradation.</p>
          </div>

          <Database size={20} />
        </div>

        <label className="degradation-label">
          Select dataset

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
          onClick={loadForecast}
          disabled={loading}
        >
          <TrendingUp size={17} />
          {loading ? "Analysing..." : "Refresh forecast"}
        </button>

      </div>

      {loading && (
        <div className="rul-loading">
          Analysing equipment degradation...
        </div>
      )}

      {error && (
        <div className="rul-error">
          <strong>Forecast unavailable</strong>
          <p>{error}</p>
        </div>
      )}

      {result && (

        <>
          <section className="degradation-metrics">

            <div className="dashboard-panel degradation-metric">
              <Activity size={20} />
              <span>Current RMS</span>
              <strong>{Number(currentRMS).toFixed(5)}</strong>
            </div>

            <div className="dashboard-panel degradation-metric">
              <Database size={20} />
              <span>Baseline RMS</span>
              <strong>{Number(baseline).toFixed(5)}</strong>
            </div>

            <div className="dashboard-panel degradation-metric">
              <AlertTriangle size={20} />
              <span>Warning threshold</span>
              <strong>{Number(warning).toFixed(5)}</strong>
            </div>

            <div className="dashboard-panel degradation-metric">
              <TrendingUp size={20} />
              <span>Critical threshold</span>
              <strong>{Number(critical).toFixed(5)}</strong>
            </div>

          </section>

          <section className="dashboard-panel degradation-chart-panel">

            <div className="panel-header">
              <div>
                <h3>Predicted degradation trend</h3>
                <p>Forecasted RMS values across future windows.</p>
              </div>

              <TrendingUp size={20} />
            </div>

            {chartData.length > 0 ? (

              <div style={{ width: "100%", height: 330 }}>

                <ResponsiveContainer width="100%" height="100%">

                  <AreaChart data={chartData}>

                    <defs>
                      <linearGradient
                        id="degradationGradient"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="#8DB9F0"
                          stopOpacity={0.4}
                        />

                        <stop
                          offset="100%"
                          stopColor="#8DB9F0"
                          stopOpacity={0.02}
                        />
                      </linearGradient>
                    </defs>

                    <CartesianGrid
                      stroke="#edf0f5"
                      vertical={false}
                    />

                    <XAxis
                      dataKey="cycle"
                      label={{
                        value: "Forecast window",
                        position: "insideBottom",
                        offset: -5,
                      }}
                    />

                    <YAxis />

                    <Tooltip />

                    {Number.isFinite(Number(warning)) && (
                      <ReferenceLine
                        y={Number(warning)}
                        stroke="#E8A05C"
                        strokeDasharray="5 5"
                        label="Warning"
                      />
                    )}

                    {Number.isFinite(Number(critical)) && (
                      <ReferenceLine
                        y={Number(critical)}
                        stroke="#D66C6C"
                        strokeDasharray="5 5"
                        label="Critical"
                      />
                    )}

                    <Area
                      type="monotone"
                      dataKey="rms"
                      stroke="#75A5DE"
                      strokeWidth={2.5}
                      fill="url(#degradationGradient)"
                    />

                  </AreaChart>

                </ResponsiveContainer>

              </div>

            ) : (
              <p>No forecast values available.</p>
            )}

          </section>

          <section className="dashboard-panel degradation-condition">

            <div className="panel-header">
              <div>
                <h3>Equipment condition assessment</h3>
                <p>Condition reported by the forecasting API.</p>
              </div>
            </div>

            <div className="condition-result">

              {isCritical || isWarning ? (
                <AlertTriangle size={28} />
              ) : (
                <CheckCircle size={28} />
              )}

              <div>
                <span>Current condition</span>
                <strong>{String(condition)}</strong>
              </div>

            </div>

            <p className="result-description">
              Dataset: {dataset} ·
              Forecast method: {result.method || "Not specified"}
            </p>

            <details className="raw-result">
              <summary>View complete API response</summary>
              <pre>{JSON.stringify(result, null, 2)}</pre>
            </details>

          </section>

        </>

      )}

    </div>
  );
}

export default DegradationForecast;