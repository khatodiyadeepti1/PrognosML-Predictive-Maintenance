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
  Legend,
} from "recharts";

import {
  TrendingUp,
  Activity,
  AlertTriangle,
  CheckCircle,
  Database,
  Server,
} from "lucide-react";


function DegradationForecast() {

  const [dataset, setDataset] = useState("1st_test");
  const [result, setResult] = useState(null);
  const [selectedIndex, setSelectedIndex] = useState(0);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");


  // --------------------------------------------------
  // LOAD DEGRADATION DATA
  // --------------------------------------------------

  async function loadForecast() {

    try {

      setLoading(true);
      setError("");
      setResult(null);
      setSelectedIndex(0);

      const response = await fetch(
        `/api/degradation/${encodeURIComponent(dataset)}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || `API Error: ${response.status}`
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


  // --------------------------------------------------
  // NORMALIZE API RESPONSE
  // --------------------------------------------------

  const items = result
    ? result.engines || result.recordings || [result]
    : [];

  const selectedResult = items[selectedIndex] || null;


  // --------------------------------------------------
  // EXTRACT METRICS
  // --------------------------------------------------

  const currentRMS =
    selectedResult?.current_rms ??
    selectedResult?.current_value;

  const baseline =
    selectedResult?.baseline_rms ??
    selectedResult?.baseline;

  const warning =
    selectedResult?.warning_threshold;

  const critical =
    selectedResult?.critical_threshold;

  const condition =
    selectedResult?.current_condition ??
    selectedResult?.forecast_condition ??
    "Unknown";

  const forecast =
    selectedResult?.forecast_rms ??
    selectedResult?.forecast_values ??
    [];

  const historical =
    selectedResult?.historical_values ?? [];


  // --------------------------------------------------
  // CHART DATA
  // --------------------------------------------------

  const chartData = [

    ...historical.map((value, index) => ({

      step: index + 1,

      historical: Number(value),

      forecast: null,

    })),

    ...forecast.map((value, index) => ({

      step: historical.length + index + 1,

      historical: null,

      forecast: Number(value),

    })),

  ].filter(item =>

    (Number.isFinite(item.historical) ||
      Number.isFinite(item.forecast))

  );


  // --------------------------------------------------
  // CONDITION COLORS
  // --------------------------------------------------

  const normalizedCondition = String(condition).toLowerCase();

  const isCritical = normalizedCondition === "critical";

  const isWarning = normalizedCondition === "warning";

  const isNormal = normalizedCondition === "normal";


  // --------------------------------------------------
  // FORMAT NUMBERS
  // --------------------------------------------------

  const formatValue = (value) => {

    if (value === null || value === undefined ||
        !Number.isFinite(Number(value))) {

      return "N/A";

    }

    return Number(value).toFixed(5);

  };


  // --------------------------------------------------
  // UI
  // --------------------------------------------------

  return (

    <div className="module-page degradation-page">

      <p className="eyebrow">
        <span />
        PREDICTIVE ANALYSIS / DEGRADATION
      </p>


      <h1>Degradation Forecasting</h1>

      <p>
        Monitor equipment degradation and estimate future
        condition using historical sensor measurements.
      </p>


      {/* DATASET CONFIGURATION */}

      <div className="dashboard-panel degradation-controls">

        <div className="panel-header">

          <div>

            <h3>Forecast Configuration</h3>

            <p>Select a dataset to analyse equipment degradation.</p>

          </div>

          <Database size={20} />

        </div>


        <label className="degradation-label">

          Select Dataset

          <select
            value={dataset}
            onChange={e => setDataset(e.target.value)}
          >

            <optgroup label="NASA C-MAPSS">

              <option value="FD001">FD001</option>
              <option value="FD002">FD002</option>
              <option value="FD003">FD003</option>
              <option value="FD004">FD004</option>

            </optgroup>


            <optgroup label="IMS Bearing">

              <option value="1st_test">IMS Dataset 1</option>
              <option value="2nd_test">IMS Dataset 2</option>
              <option value="3rd_test">IMS Dataset 3</option>

            </optgroup>


            <optgroup label="CWRU Bearing">

              <option value="cwru">CWRU Bearing</option>

            </optgroup>

          </select>

        </label>


        <button
          className="primary-button"
          onClick={loadForecast}
          disabled={loading}
        >

          <TrendingUp size={17} />

          {loading ? "Analysing..." : "Refresh Forecast"}

        </button>

      </div>



      {/* LOADING */}

      {loading && (

        <div className="rul-loading">

          Analysing equipment degradation...

        </div>

      )}



      {/* ERROR */}

      {error && (

        <div className="rul-error">

          <strong>Forecast Unavailable</strong>

          <p>{error}</p>

        </div>

      )}



      {/* RESULTS */}

      {result && !loading && (

        <>

          {/* DATASET INFORMATION */}

          <div className="dashboard-panel degradation-info">

            <div className="panel-header">

              <div>

                <h3>Dataset Information</h3>

                <p>
                  {result.source || "Equipment degradation analysis"}
                </p>

              </div>

              <Server size={20} />

            </div>


            <div className="degradation-summary">

              <div>

                <span>Dataset</span>

                <strong>{dataset.toUpperCase()}</strong>

              </div>


              <div>

                <span>Equipment</span>

                <strong>
                  {result.equipment_type ||
                    selectedResult?.item ||
                    "Bearing"}
                </strong>

              </div>


              <div>

                <span>Total Records</span>

                <strong>{items.length}</strong>

              </div>

            </div>

          </div>



          {/* ENGINE / RECORDING SELECTOR */}

          {items.length > 1 && (

            <div className="dashboard-panel degradation-controls">

              <h3>
                Select Equipment
              </h3>

              <p>
                Choose an engine or recording to view its individual
                degradation analysis.
              </p>


              <select

                value={selectedIndex}

                onChange={e =>
                  setSelectedIndex(Number(e.target.value))
                }

              >

                {items.map((item, index) => (

                  <option key={index} value={index}>

                    {item.item ||
                      item.filename ||
                      `Equipment ${index + 1}`}

                  </option>

                ))}

              </select>

            </div>

          )}



          {selectedResult && (

            <>

              {/* METRICS */}

              <section className="degradation-metrics">


                <div className="dashboard-panel degradation-metric">

                  <Activity size={20} />

                  <span>Current RMS</span>

                  <strong>
                    {formatValue(currentRMS)}
                  </strong>

                </div>


                <div className="dashboard-panel degradation-metric">

                  <Database size={20} />

                  <span>Baseline RMS</span>

                  <strong>
                    {formatValue(baseline)}
                  </strong>

                </div>


                <div className="dashboard-panel degradation-metric">

                  <AlertTriangle size={20} />

                  <span>Warning Threshold</span>

                  <strong>
                    {formatValue(warning)}
                  </strong>

                </div>


                <div className="dashboard-panel degradation-metric">

                  <TrendingUp size={20} />

                  <span>Critical Threshold</span>

                  <strong>
                    {formatValue(critical)}
                  </strong>

                </div>


              </section>



              {/* DEGRADATION CHART */}

              <section className="dashboard-panel degradation-chart-panel">

                <div className="panel-header">

                  <div>

                    <h3>Degradation Trend Analysis</h3>

                    <p>
                      Historical measurements and predicted future
                      degradation.
                    </p>

                  </div>

                  <TrendingUp size={20} />

                </div>


                {chartData.length > 0 ? (

                  <div style={{ width: "100%", height: 350 }}>

                    <ResponsiveContainer width="100%" height="100%">

                      <AreaChart data={chartData}>

                        <defs>

                          <linearGradient
                            id="historicalGradient"
                            x1="0"
                            y1="0"
                            x2="0"
                            y2="1"
                          >

                            <stop
                              offset="0%"
                              stopColor="#75A5DE"
                              stopOpacity={0.35}
                            />

                            <stop
                              offset="100%"
                              stopColor="#75A5DE"
                              stopOpacity={0.02}
                            />

                          </linearGradient>


                          <linearGradient
                            id="forecastGradient"
                            x1="0"
                            y1="0"
                            x2="0"
                            y2="1"
                          >

                            <stop
                              offset="0%"
                              stopColor="#E8A05C"
                              stopOpacity={0.3}
                            />

                            <stop
                              offset="100%"
                              stopColor="#E8A05C"
                              stopOpacity={0.02}
                            />

                          </linearGradient>

                        </defs>


                        <CartesianGrid
                          stroke="#edf0f5"
                          vertical={false}
                        />


                        <XAxis
                          dataKey="step"
                          label={{
                            value: "Time Window",
                            position: "insideBottom",
                            offset: -5,
                          }}
                        />


                        <YAxis />


                        <Tooltip />


                        <Legend />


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
                          dataKey="historical"
                          name="Historical RMS"
                          stroke="#75A5DE"
                          strokeWidth={2.5}
                          fill="url(#historicalGradient)"
                          connectNulls={false}
                        />


                        <Area
                          type="monotone"
                          dataKey="forecast"
                          name="Predicted RMS"
                          stroke="#E8A05C"
                          strokeWidth={2.5}
                          strokeDasharray="6 4"
                          fill="url(#forecastGradient)"
                          connectNulls={false}
                        />


                      </AreaChart>

                    </ResponsiveContainer>

                  </div>

                ) : (

                  <p>No historical or forecast data available.</p>

                )}


              </section>



              {/* EQUIPMENT CONDITION */}

              <section className="dashboard-panel degradation-condition">

                <div className="panel-header">

                  <div>

                    <h3>Equipment Condition Assessment</h3>

                    <p>
                      Current condition reported by the forecasting API.
                    </p>

                  </div>

                </div>


                <div className="condition-result">

                  {isCritical || isWarning ? (

                    <AlertTriangle size={28} />

                  ) : (

                    <CheckCircle size={28} />

                  )}


                  <div>

                    <span>Current Condition</span>

                    <strong>
                      {String(condition)}
                    </strong>

                  </div>

                </div>


                <p className="result-description">

                  Dataset: {dataset.toUpperCase()} ·

                  Equipment: {selectedResult.item || "N/A"} ·

                  Forecast Method: {selectedResult.method || "Not specified"}

                </p>


                <p>

                  Historical Measurements: {historical.length}

                  {" · "}

                  Forecast Horizon: {forecast.length}

                </p>


                {selectedResult.interpretation && (

                  <p className="result-description">

                    {selectedResult.interpretation}

                  </p>

                )}


                {selectedResult.forecast_caveat && (

                  <p className="result-description">

                    {selectedResult.forecast_caveat}

                  </p>

                )}


                <details className="raw-result">

                  <summary>View Complete API Response</summary>

                  <pre>
                    {JSON.stringify(selectedResult, null, 2)}
                  </pre>

                </details>


              </section>

            </>

          )}

        </>

      )}

    </div>

  );

}


export default DegradationForecast;
