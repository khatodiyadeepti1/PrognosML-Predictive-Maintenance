import { useState } from "react";

import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  Search,
  ShieldAlert,
  TrendingUp,
  TrendingDown,
  Minus,
  Wrench,
  Zap,
  Info,
  RefreshCw,
  CircleAlert,
  Settings2,
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";


const API = "/api";


const severityColors = {

  Normal: "#16a36a",

  Moderate: "#d69e24",

  High: "#ea7833",

  Critical: "#dc4545"

};


function formatLabel(value) {

  return String(value || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, char => char.toUpperCase());

}


function SeverityBadge({ severity }) {

  const color =
    severityColors[severity] || "#64748b";

  return (

    <span
      className="fd-severity"
      style={{
        color,
        background: `${color}18`,
        borderColor: `${color}45`
      }}
    >

      <span
        className="fd-severity-dot"
        style={{ background: color }}
      />

      {severity || "Unknown"}

    </span>

  );

}


function TrendIcon({ trend }) {

  if (trend === "Increasing") {

    return (
      <span className="fd-trend increasing">
        <TrendingUp size={15} />
        Increasing
      </span>
    );

  }

  if (trend === "Decreasing") {

    return (
      <span className="fd-trend decreasing">
        <TrendingDown size={15} />
        Decreasing
      </span>
    );

  }

  if (trend === "Stable") {

    return (
      <span className="fd-trend stable">
        <Minus size={15} />
        Stable
      </span>
    );

  }

  return (
    <span className="fd-trend stable">
      Insufficient data
    </span>
  );

}


function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color
}) {

  return (

    <div className="fd-metric-card">

      <div
        className="fd-metric-icon"
        style={{
          color,
          background: `${color}17`
        }}
      >

        <Icon size={21} />

      </div>

      <div>

        <span className="fd-metric-title">
          {title}
        </span>

        <h2>{value ?? 0}</h2>

        <span className="fd-metric-subtitle">
          {subtitle}
        </span>

      </div>

    </div>

  );

}


export default function FaultDiagnosis() {

  const [dataset, setDataset] = useState("FD001");

  const [engineId, setEngineId] = useState("1");

  const [channel, setChannel] = useState("");

  const [filename, setFilename] = useState(
    "100_Normal_3.mat"
  );

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const [sortBy, setSortBy] = useState("deviation_score");


  const isCmapss = dataset.startsWith("FD");

  const isIms = dataset.includes("test");

  const isCwru = dataset === "cwru";


  async function runDiagnosis(e) {

    e.preventDefault();

    setLoading(true);

    setError("");

    setResult(null);

    try {

      const params = new URLSearchParams();

      params.set("dataset", dataset);

      if (isCmapss) {

        params.set(
          "engine_id",
          engineId
        );

      }

      if (isIms && channel !== "") {

        params.set(
          "channel",
          channel
        );

      }

      if (isCwru) {

        params.set(
          "filename",
          filename.trim()
        );

      }

      const response = await fetch(
        `${API}/fault-diagnosis?${params.toString()}`
      );

      const data = await response.json();

      if (!response.ok) {

        throw new Error(
          data.detail || "Diagnosis failed."
        );

      }

      setResult(data);

    } catch (err) {

      setError(err.message);

    } finally {

      setLoading(false);

    }

  }


  function resetResults() {

    setResult(null);

    setError("");

  }


  const sensors = [
    ...(result?.sensor_analysis || [])
  ].sort((a, b) => {

    if (sortBy === "severity") {

      const order = {
        Critical: 4,
        High: 3,
        Moderate: 2,
        Normal: 1
      };

      return (
        (order[b.severity] || 0) -
        (order[a.severity] || 0)
      );

    }

    return (
      (b[sortBy] || 0) -
      (a[sortBy] || 0)
    );

  });


  const summary = result?.diagnostic_summary;


  const probabilityData = Object.entries(
    result?.fault_probabilities || {}
  ).map(([name, value]) => ({

    name: formatLabel(name),

    probability: value

  }));


  const featureImportance = (
    result?.feature_importance || []
  ).map(item => ({

    name: item.feature,

    importance: item.importance

  }));


  return (

    <div className="fault-diagnosis-page">


      {/* HEADER */}

      <div className="fd-header">

        <div>

          <div className="fd-eyebrow">

            <Cpu size={15} />

            PROGNOSML INTELLIGENCE

          </div>

          <h1>Intelligent Fault Diagnosis</h1>

          <p>
            Detect abnormal equipment behaviour,
            identify affected measurements and
            generate diagnostic recommendations.
          </p>

        </div>


        <div className="fd-header-badge">

          <Activity size={17} />

          MULTI-DATASET ANALYSIS

        </div>

      </div>


      {/* DATASET SELECTION */}

      <div className="fd-panel">

        <div className="fd-panel-heading">

          <div className="fd-heading-icon">

            <Database size={19} />

          </div>

          <div>

            <h3>Diagnostic Configuration</h3>

            <p>
              Select a dataset and equipment instance.
            </p>

          </div>

        </div>


        <form onSubmit={runDiagnosis}>

          <div className="fd-form-grid">


            <div className="fd-field">

              <label>Dataset</label>

              <select
                value={dataset}
                onChange={e => {

                  setDataset(e.target.value);

                  resetResults();

                }}
              >

                <optgroup label="NASA C-MAPSS">

                  <option value="FD001">FD001</option>

                  <option value="FD002">FD002</option>

                  <option value="FD003">FD003</option>

                  <option value="FD004">FD004</option>

                </optgroup>


                <optgroup label="IMS Bearing">

                  <option value="1st_test">
                    1st Test
                  </option>

                  <option value="2nd_test">
                    2nd Test
                  </option>

                  <option value="3rd_test">
                    3rd Test
                  </option>

                </optgroup>


                <optgroup label="CWRU Bearing">

                  <option value="cwru">
                    CWRU Bearing
                  </option>

                </optgroup>

              </select>

            </div>


            {isCmapss && (

              <div className="fd-field">

                <label>Engine ID</label>

                <input
                  type="number"
                  min="1"
                  value={engineId}
                  onChange={e => {

                    setEngineId(e.target.value);

                    resetResults();

                  }}
                  required
                />

              </div>

            )}


            {isIms && (

              <div className="fd-field">

                <label>Channel</label>

                <select
                  value={channel}
                  onChange={e => {

                    setChannel(e.target.value);

                    resetResults();

                  }}
                >

                  <option value="">
                    All Available Channels
                  </option>

                  <option value="1">
                    Channel 1
                  </option>

                  <option value="2">
                    Channel 2
                  </option>

                  <option value="3">
                    Channel 3
                  </option>

                  <option value="4">
                    Channel 4
                  </option>

                </select>

              </div>

            )}


            {isCwru && (

              <div className="fd-field fd-file-field">

                <label>CWRU MAT Filename</label>

                <input
                  type="text"
                  value={filename}
                  onChange={e => {

                    setFilename(e.target.value);

                    resetResults();

                  }}
                  placeholder="100_Normal_3.mat"
                  required
                />

              </div>

            )}


          </div>


          <div className="fd-form-footer">

            <div className="fd-dataset-info">

              <Info size={15} />

              {isCmapss &&
                "Engine degradation and sensor deviation analysis."}

              {isIms &&
                "Bearing vibration analysis across available channels."}

              {isCwru &&
                "Trained XGBoost bearing fault classification."}

            </div>


            <button
              type="submit"
              className="fd-run-button"
              disabled={loading}
            >

              {loading ? (

                <>
                  <RefreshCw
                    size={17}
                    className="fd-spin"
                  />

                  Analysing...

                </>

              ) : (

                <>
                  <Search size={17} />

                  Run Diagnosis

                </>

              )}

            </button>

          </div>

        </form>

      </div>


      {/* ERROR */}

      {error && (

        <div className="fd-error">

          <CircleAlert size={19} />

          <div>

            <strong>Diagnosis Error</strong>

            <p>{error}</p>

          </div>

        </div>

      )}


      {/* RESULTS */}

      {result && (

        <div className="fd-results">


          {/* RESULT HEADING */}

          <div className="fd-result-heading">

            <div>

              <div className="fd-eyebrow">
                ANALYSIS COMPLETE
              </div>

              <h2>Fault Localization & Diagnostic Analysis</h2>

              <p>
                {result.source} ·{" "}
                {result.equipment || result.filename}
              </p>

            </div>


            <SeverityBadge
              severity={
                summary?.condition ||
                result.predicted_condition
              }
            />

          </div>


          {/* SUMMARY CARD */}

          <div
            className="fd-detection-card"
            style={{
              borderLeftColor:
                severityColors[
                  summary?.condition ||
                  result.predicted_condition
                ] || "#64748b"
            }}
          >

            <div className="fd-detection-top">

              <div>

                <span className="fd-detection-label">

                  DETECTION SUMMARY

                </span>

                <h2>

                  {formatLabel(
                    result.predicted_fault ||
                    result.predicted_condition
                  )}

                </h2>

              </div>


              <div
                className="fd-detection-icon"
                style={{
                  color:
                    severityColors[
                      summary?.condition ||
                      result.predicted_condition
                    ] || "#64748b"
                }}
              >

                {(summary?.condition === "Normal" ||
                  result.predicted_condition === "Normal") ? (

                  <CheckCircle2 size={32} />

                ) : (

                  <AlertTriangle size={32} />

                )}

              </div>

            </div>


            <p>
              {summary?.summary || result.message}
            </p>


            <div className="fd-detection-bottom">

              <span>
                <strong>Dataset:</strong> {result.dataset}
              </span>

              {result.engine_id && (

                <span>
                  <strong>Engine:</strong> {result.engine_id}
                </span>

              )}

              {result.cycle && (

                <span>
                  <strong>Cycle:</strong> {result.cycle}
                </span>

              )}

              {result.windows_analyzed && (

                <span>
                  <strong>Windows:</strong>{" "}
                  {result.windows_analyzed}
                </span>

              )}

              {result.confidence != null && (

                <span>
                  <strong>Confidence:</strong>{" "}
                  {result.confidence}%
                </span>

              )}

            </div>

          </div>


          {/* METRICS */}

          {summary && (

            <div className="fd-metrics-grid">

              <MetricCard
                title="Total Features"
                value={summary.total_sensors}
                subtitle="Measurements analysed"
                icon={Gauge}
                color="#5378d8"
              />

              <MetricCard
                title="Abnormal"
                value={summary.abnormal_count}
                subtitle="Outside normal threshold"
                icon={AlertTriangle}
                color="#df783c"
              />

              <MetricCard
                title="Critical"
                value={summary.critical_count}
                subtitle="Highest deviation"
                icon={ShieldAlert}
                color="#d94343"
              />

              <MetricCard
                title="Normal"
                value={summary.normal_count}
                subtitle="Within threshold"
                icon={CheckCircle2}
                color="#16a36a"
              />

            </div>

          )}


          {/* FAULT CLASSIFICATION */}

          {result.fault_classification_available && (

            <div className="fd-panel">

              <div className="fd-panel-heading">

                <div className="fd-heading-icon">
                  <Zap size={19} />
                </div>

                <div>

                  <h3>Fault Classification Probabilities</h3>

                  <p>
                    Average model probabilities across
                    the analysed recording windows.
                  </p>

                </div>

              </div>


              <div className="fd-probability-list">

                {probabilityData.map(item => (

                  <div
                    className="fd-probability-item"
                    key={item.name}
                  >

                    <div className="fd-probability-header">

                      <strong>{item.name}</strong>

                      <span>{item.probability}%</span>

                    </div>


                    <div className="fd-progress">

                      <div
                        style={{
                          width: `${item.probability}%`
                        }}
                      />

                    </div>

                  </div>

                ))}

              </div>

            </div>

          )}


          {/* LOCALIZATION */}


{/* SENSOR BEHAVIOUR EXPLANATION */}

{sensors.filter(item => item.status === "Abnormal").length > 0 && (

  <div className="fd-panel fd-why-panel">

    <div className="fd-panel-heading">

      <div className="fd-heading-icon">
        <AlertTriangle size={19} />
      </div>

      <div>
        <h3>Why Are These Sensors Abnormal?</h3>

        <p>
          Each sensor is compared against its own reference behaviour.
          These explanations help identify unusual measurement patterns.
        </p>
      </div>

    </div>


    <div className="fd-why-grid">

      {sensors
        .filter(item => item.status === "Abnormal")
        .map((item, index) => (

          <div
            className="fd-why-card"
            key={`${item.sensor}-explanation-${index}`}
          >

            {/* SENSOR NAME AND SEVERITY */}

            <div className="fd-why-card-header">

              <h4>{item.sensor}</h4>

              <SeverityBadge severity={item.severity} />

            </div>


            {/* BASELINE AND CURRENT READING */}

            <div className="fd-why-values">

              <div>
                <span>Reference Baseline</span>

                <strong>
                  {Number(item.baseline).toFixed(5)}
                </strong>
              </div>

              <div>
                <span>Current Reading</span>

                <strong>
                  {Number(item.current).toFixed(5)}
                </strong>
              </div>

            </div>


            {/* DEVIATION INFORMATION */}

            <div className="fd-why-deviation">

              <div>
                <span>Deviation</span>

                <strong>
                  {item.deviation_percent != null
  ? `${Number(item.deviation_percent).toFixed(6)}%`
  : `${item.deviation_score} σ`}
                </strong>
              </div>

              <div>
                <span>Trend</span>

                <strong className="fd-why-trend">
                  {item.trend}
                </strong>
              </div>

            </div>


            {/* WHY THE SENSOR WAS FLAGGED */}

            <div className="fd-why-explanation">

              <h5>
                <AlertTriangle size={15} />
                Why Flagged?
              </h5>

              <p>
                {item.why_flagged ||
                  "The sensor has deviated from its reference behaviour."}
              </p>

            </div>


            {/* POSSIBLE INDICATION */}

            <div className="fd-why-explanation">

              <h5>
                <Info size={15} />
                Possible Indication
              </h5>

              <p>
                {item.possible_indication ||
                  item.interpretation ||
                  "Further investigation is required."}
              </p>

            </div>


            {/* BASELINE INFORMATION */}

            {item.baseline_note && (

              <div className="fd-why-note">

                <Info size={14} />

                <span>{item.baseline_note}</span>

              </div>

            )}

          </div>

        ))}

    </div>

  </div>

)}
          {/* SENSOR ANALYSIS */}

          {sensors.length > 0 && (

            <div className="fd-panel">

              <div className="fd-panel-heading">

                <div className="fd-heading-icon">
                  <Activity size={19} />
                </div>

                <div>

                  <h3>Detailed Sensor Analysis</h3>

                  <p>
                    Baseline comparison, deviation,
                    severity and measurement trends.
                  </p>

                </div>

              </div>


              <div className="fd-table-toolbar">

                <span>
                  {sensors.length} measurements
                </span>

                <select
                  value={sortBy}
                  onChange={e => setSortBy(e.target.value)}
                >

                  <option value="deviation_score">
                    Sort by deviation
                  </option>

                  <option value="severity">
                    Sort by severity
                  </option>

                </select>

              </div>


              <div className="fd-table-wrapper">

                <table className="fd-table">

                  <thead>

                    <tr>

                      <th>Feature</th>

                      {isIms && <th>Channel</th>}

                      <th>Baseline</th>

                      <th>Current</th>

                      <th>Deviation</th>

                      <th>Severity</th>

                      <th>Trend</th>

                    </tr>

                  </thead>


                  <tbody>

                    {sensors.map((item, index) => (

                      <tr key={`${item.sensor}-${index}`}>

                        <td>

                          <strong>
                            {item.sensor}
                          </strong>

                        </td>


                        {isIms && (

                          <td>
                            {item.channel}
                          </td>

                        )}


                        <td>
                          {Number(item.baseline).toFixed(5)}
                        </td>


                        <td>
                          {Number(item.current).toFixed(5)}
                        </td>


                        <td>

                          <strong>
                            {item.deviation_score} σ
                          </strong>

                        </td>


                        <td>

                          <SeverityBadge
                            severity={item.severity}
                          />

                        </td>


                        <td>

                          <TrendIcon
                            trend={item.trend}
                          />

                        </td>

                      </tr>

                    ))}

                  </tbody>

                </table>

              </div>

            </div>

          )}


          {/* CWRU FEATURE IMPORTANCE */}

          {featureImportance.length > 0 && (

            <div className="fd-panel">

              <div className="fd-panel-heading">

                <div className="fd-heading-icon">
                  <TrendingUp size={19} />
                </div>

                <div>

                  <h3>Model Feature Importance</h3>

                  <p>
                    Global model importance scores,
                    not recording-specific causal effects.
                  </p>

                </div>

              </div>


              <div className="fd-chart">

                <ResponsiveContainer
                  width="100%"
                  height={300}
                >

                  <BarChart
                    data={featureImportance}
                    layout="vertical"
                    margin={{
                      left: 30,
                      right: 25
                    }}
                  >

                    <CartesianGrid
                      strokeDasharray="3 3"
                      horizontal={false}
                    />

                    <XAxis
                      type="number"
                    />

                    <YAxis
                      type="category"
                      dataKey="name"
                      width={130}
                      tick={{ fontSize: 11 }}
                    />

                    <Tooltip />

                    <Bar
                      dataKey="importance"
                      fill="#5378d8"
                      radius={[0, 5, 5, 0]}
                    />

                  </BarChart>

                </ResponsiveContainer>

              </div>

            </div>

          )}


          {/* MAINTENANCE */}

          <div className="fd-maintenance-card">

            <div className="fd-maintenance-icon">

              <Wrench size={23} />

            </div>

            <div>

              <span>
                MAINTENANCE RECOMMENDATION
              </span>

              <h3>
                Recommended Action
              </h3>

              <p>
                {result.maintenance_recommendation}
              </p>

            </div>

          </div>


          {/* DISCLAIMER */}

          <div className="fd-disclaimer-box">

            <Info size={17} />

            <p>
              {result.message}
              {" "}
              This system provides decision-support
              indicators. Results should be verified
              through appropriate engineering inspection.
            </p>

          </div>


        </div>

      )}


      {/* EMPTY STATE */}

      {!result && !loading && !error && (

        <div className="fd-empty-state">

          <div className="fd-empty-icon">

            <Cpu size={34} />

          </div>

          <h3>Ready for Diagnostic Analysis</h3>

          <p>
            Select your dataset and equipment instance,
            then run the diagnostic analysis to view
            sensor behaviour and fault information.
          </p>

        </div>

      )}


    </div>

  );

}