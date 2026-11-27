import { useEffect, useState } from "react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
} from "recharts";

import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Database,
  TrendingUp,
  Server,
} from "lucide-react";


function AnomalyDetection() {

  const [dataset, setDataset] = useState("1st_test");

  const [result, setResult] = useState(null);

  const [selectedIndex, setSelectedIndex] = useState(0);

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");


  async function loadAnomalies() {

    try {

      setLoading(true);

      setError("");

      setResult(null);

      setSelectedIndex(0);

      const response = await fetch(
        `/api/anomaly/${encodeURIComponent(dataset)}`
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

    loadAnomalies();

  }, [dataset]);


  const records = result?.records || [];

  const selected = records[selectedIndex] || null;

  const anomalies = selected?.anomalous_windows || [];
  const isCmapss = dataset.startsWith("FD");
const isIMS = dataset.includes("test");
const isCWRU = dataset.toLowerCase() === "cwru";


  const totalWindows = result?.total_windows ?? 0;

  const anomalyCount = result?.anomaly_count ?? 0;

  const normalCount = result?.normal_count ?? 0;

  const detectionRate = result?.detection_rate ?? 0;


  const chartData = anomalies.map((item, index) => ({

    index: index + 1,

    score: Number(item.anomaly_score),

  })).filter(item => Number.isFinite(item.score));


  return (

    <div className="module-page anomaly-page">


      <p className="eyebrow">

        <span />

        PREDICTIVE ANALYSIS / ANOMALY DETECTION

      </p>


      <h1>Anomaly Detection</h1>


      <p>

        Identify unusual equipment behaviour and abnormal
        sensor patterns using historical sensor data.

      </p>



      {/* DATASET CONFIGURATION */}

      <div className="dashboard-panel degradation-controls">


        <div className="panel-header">

          <div>

            <h3>Dataset Configuration</h3>

            <p>
              Select an equipment dataset for anomaly analysis.
            </p>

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

              <option value="cwru">CWRU</option>

            </optgroup>

          </select>

        </label>


        <button

          className="primary-button"

          onClick={loadAnomalies}

          disabled={loading}

        >

          <Activity size={17} />

          {loading ? "Analysing..." : "Run Anomaly Detection"}

        </button>


      </div>



      {/* LOADING */}

      {loading && (

        <div className="rul-loading">

          Analysing sensor observations...

        </div>

      )}



      {/* ERROR */}

      {error && (

        <div className="rul-error">

          <strong>Analysis Unavailable</strong>

          <p>{error}</p>

        </div>

      )}



      {/* RESULTS */}

      {result && !loading && (

        <>


          {/* SUMMARY CARDS */}

          <section className="degradation-metrics">


            <div className="dashboard-panel degradation-metric">

              <Database size={20} />

              <span>Total Windows</span>

              <strong>{totalWindows}</strong>

              <small>Analysed observations</small>

            </div>


            <div className="dashboard-panel degradation-metric">

              <AlertTriangle size={20} />

              <span>Anomalies Detected</span>

              <strong>{anomalyCount}</strong>

              <small>Abnormal observations</small>

            </div>


            <div className="dashboard-panel degradation-metric">

              <CheckCircle size={20} />

              <span>Normal Observations</span>

              <strong>{normalCount}</strong>

              <small>Normal observations</small>

            </div>


            <div className="dashboard-panel degradation-metric">

              <TrendingUp size={20} />

              <span>Detection Rate</span>

              <strong>{detectionRate}%</strong>

              <small>Percentage of anomalies</small>

            </div>


          </section>



          {/* DATASET INFORMATION */}

          <section className="dashboard-panel">


            <div className="panel-header">

              <div>

                <h3>Dataset Information</h3>

                <p>{result.source}</p>

              </div>

              <Server size={20} />

            </div>


            <div className="degradation-summary">


              <div>

                <span>Dataset</span>

                <strong>{dataset.toUpperCase()}</strong>

              </div>


              <div>

                <span>Analysis Level</span>

                <strong>{result.analysis_level}</strong>

              </div>


              <div>

                <span>Total Equipment</span>

                <strong>{result.total_entities}</strong>

              </div>


              <div>

                <span>Detection Method</span>

                <strong>{result.method}</strong>

              </div>


            </div>


          </section>



          {/* EQUIPMENT SELECTOR */}

          <section className="dashboard-panel">


            <div className="panel-header">

              <div>

                <h3>Equipment Analysis</h3>

                <p>Select an engine or recording.</p>

              </div>

              <Database size={20} />

            </div>


            <select

              value={selectedIndex}

              onChange={e =>
                setSelectedIndex(Number(e.target.value))
              }

            >

              {records.map((item, index) => (

                <option key={index} value={index}>

                  {item.item}

                </option>

              ))}

            </select>


            {selected && (

              <div className="degradation-summary">


                <div>

                  <span>Equipment</span>

                  <strong>{selected.item}</strong>

                </div>


                <div>

                  <span>Total Windows</span>

                  <strong>{selected.total_windows}</strong>

                </div>


                <div>

                  <span>Anomalies</span>

                  <strong>{selected.anomaly_count}</strong>

                </div>


                <div>

                  <span>Detection Rate</span>

                  <strong>{selected.detection_rate}%</strong>

                </div>


              </div>

            )}


          </section>



          {/* ANOMALY SCORE CHART */}

          <section className="dashboard-panel degradation-chart-panel">


            <div className="panel-header">

              <div>

                <h3>Anomaly Score Distribution</h3>

                <p>
                  Lower decision scores indicate more unusual
                  observations.
                </p>

              </div>

              <Activity size={20} />

            </div>


            {chartData.length > 0 ? (

              <div style={{ width: "100%", height: 330 }}>

                <ResponsiveContainer width="100%" height="100%">

                  <AreaChart data={chartData}>


                    <CartesianGrid
                      stroke="#edf0f5"
                      vertical={false}
                    />


                    <XAxis dataKey="index" />


                    <YAxis />


                    <Tooltip />


                    <Area

                      type="monotone"

                      dataKey="score"

                      name="Anomaly Score"

                      stroke="#75A5DE"

                      fill="#75A5DE"

                      fillOpacity={0.2}

                    />


                  </AreaChart>

                </ResponsiveContainer>

              </div>

            ) : (

              <p>No anomalous observations found for this equipment.</p>

            )}


          </section>



         {/* ANOMALY DETAILS */}

<section className="dashboard-panel">

  <div className="panel-header">

    <div>
      <h3>Detected Anomalies</h3>
      <p>
        Abnormal sensor observations for the selected equipment.
      </p>
    </div>

    <AlertTriangle size={20} />

  </div>

  {anomalies.length > 0 ? (

    <div style={{ overflowX: "auto" }}>

      <table className="anomaly-table">

        <thead>

          <tr>

            {isCmapss && (
              <>
                <th>Engine</th>
                <th>Cycle</th>
              </>
            )}

            {isIMS && (
              <>
                <th>Recording</th>
                <th>Channel</th>
                <th>Window</th>
              </>
            )}

            {isCWRU && (
              <>
                <th>Filename</th>
                <th>Channel</th>
                <th>Window</th>
              </>
            )}

            <th>Anomaly Score</th>
            <th>Severity</th>

            {!isCmapss && <th>RMS</th>}

          </tr>

        </thead>

        <tbody>

          {anomalies.map((item, index) => (

            <tr key={index}>

              {isCmapss && (
                <>
                  <td>{selected.item}</td>
                  <td>{item.cycle ?? "N/A"}</td>
                </>
              )}

              {isIMS && (
                <>
                  <td>{selected.item}</td>
                  <td>{selected.channel ?? result.channel ?? "N/A"}</td>
                  <td>{item.window ?? "N/A"}</td>
                </>
              )}

              {isCWRU && (
                <>
                  <td>{selected.filename || selected.item}</td>
                  <td>{selected.channel ?? "N/A"}</td>
                  <td>{item.window ?? "N/A"}</td>
                </>
              )}

              <td>
                {Number(item.anomaly_score).toFixed(6)}
              </td>

              <td>
                {item.severity || "Anomaly"}
              </td>

              {!isCmapss && (
                <td>{item.rms ?? "N/A"}</td>
              )}

            </tr>

          ))}

        </tbody>

      </table>

    </div>

  ) : (

    <div className="condition-result">

      <CheckCircle size={25} />

      <div>
        <strong>No anomalies detected</strong>
        <span>
          No abnormal observations were flagged.
        </span>
      </div>

    </div>

  )}

</section>



{/* DETECTION SUMMARY */}

<section
  className={`dashboard-panel detection-summary ${
    (selected?.anomaly_count ?? 0) > 0
      ? "detection-danger"
      : "detection-safe"
  }`}
>

  <div className="panel-header">

    <div>
      <h3>Detection Summary</h3>
      <p>Real-time equipment anomaly assessment.</p>
    </div>

    {(selected?.anomaly_count ?? 0) > 0 ? (
      <AlertTriangle size={24} />
    ) : (
      <CheckCircle size={24} />
    )}

  </div>


  <div className="detection-status-badge">

    {(selected?.anomaly_count ?? 0) > 0 ? (
      <AlertTriangle size={20} />
    ) : (
      <CheckCircle size={20} />
    )}

    <div>
      <span>Equipment Health Status</span>

      <strong>
        {(selected?.anomaly_count ?? 0) > 0
          ? "ANOMALIES DETECTED"
          : "EQUIPMENT NORMAL"}
      </strong>
    </div>

  </div>


  <p className="result-description">

    Dataset: {dataset.toUpperCase()}
    {" · "}
    Equipment: {selected?.item || "N/A"}
    {" · "}
    Anomalies: {selected?.anomaly_count ?? 0}
    {" · "}
    Method: {result.method}

  </p>


  <details className="raw-result">

    <summary>View Complete API Response</summary>

    <pre>
      {JSON.stringify(selected, null, 2)}
    </pre>

  </details>

</section>


        </>

      )}


      <div className="dashboard-panel">

        <p className="result-description">

          An anomaly indicates unusual sensor behaviour.
          It does not independently confirm equipment failure.

        </p>

      </div>


    </div>

  );

}


export default AnomalyDetection;