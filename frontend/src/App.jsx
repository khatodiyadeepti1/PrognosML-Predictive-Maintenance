import { useEffect, useState } from "react";
import FailureRisk from "./pages/FailureRisk";
import DegradationForecast from "./pages/DegradationForecast";
import AnomalyDetection from "./pages/AnomalyDetection";
import FaultDiagnosis from "./pages/FaultDiagnosis";
import MaintenanceAlerts from "./pages/MaintenanceAlerts";
import AboutModels from "./pages/AboutModels";
import RecentActivity from "./RecentActivity";
import { trackActivity } from "./activityTracker";

import {
  Activity,
  LayoutDashboard,
  Clock3,
  ShieldCheck,
  TrendingUp,
  ScanSearch,
  Cpu,
  BrainCircuit,
  Bell,
  Info,
  Search,
  ChevronDown,
  ArrowRight,
  Factory,
  Menu,
  X,
  CircleCheck,
  Database,
} from "lucide-react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";

import "./App.css";

const navigation = [
  {
    heading: "WORKSPACE",
    items: [
      { name: "Dashboard", icon: LayoutDashboard },
    ],
  },
  {
    heading: "PREDICTIVE ANALYSIS",
    items: [
      { name: "RUL Prediction", icon: Clock3 },
      { name: "Failure Risk", icon: ShieldCheck },
      { name: "Degradation Forecast", icon: TrendingUp },
      { name: "Anomaly Detection", icon: ScanSearch },
      { name: "Fault Diagnosis", icon: Cpu },
    ],
  },
  {
    heading: "INTELLIGENCE",
    items: [
      { name: "Maintenance & Alerts", icon: Bell },
    ],
  },
  {
    heading: "PROJECT",
    items: [
      { name: "About & Models", icon: Info },
    ],
  },
];

const trendData = [
  { day: "01", health: 82, previous: 75 },
  { day: "05", health: 85, previous: 79 },
  { day: "10", health: 78, previous: 81 },
  { day: "15", health: 91, previous: 83 },
  { day: "20", health: 87, previous: 80 },
  { day: "25", health: 94, previous: 86 },
  { day: "30", health: 90, previous: 84 },
];

const API = "/api";

export default function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [datasets, setDatasets] = useState([]);
  const [apiStatus, setApiStatus] = useState("checking");
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    loadDashboardData();
  }, []);

  async function loadDashboardData() {
    try {
      setApiStatus("checking");
      setApiError("");

      const response = await fetch(`${API}/rul/datasets`);

      if (!response.ok) {
        throw new Error(`Backend returned HTTP ${response.status}`);
      }

      const data = await response.json();

      const list = Array.isArray(data)
        ? data
        : data.datasets || data.data || [];

      setDatasets(list);
      setApiStatus("connected");

    } catch (error) {
      setApiStatus("error");
      setApiError(error.message);
    }
  }

  function navigate(page) {
  setActivePage(page);
  setSidebarOpen(false);

  if (page !== "Dashboard") {
    trackActivity({
      module: page,
      details: "Opened module",
    });
  }
}

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>

        <div className="brand">

          <div className="brand-icon">
            <Activity size={22} />
          </div>

          <div>
            <h2>
              Prognos<span>ML</span>
            </h2>

            <p>ENGINEERING INTELLIGENCE</p>
          </div>

          <button
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={19} />
          </button>

        </div>

        <div className="navigation">

          {navigation.map((group) => (

            <div className="nav-group" key={group.heading}>

              <p className="nav-heading">
                {group.heading}
              </p>

              {group.items.map((item) => {

                const Icon = item.icon;

                return (
                  <button
                    key={item.name}
                    className={`nav-item ${
                      activePage === item.name ? "active" : ""
                    }`}
                    onClick={() => navigate(item.name)}
                  >
                    <Icon size={17} strokeWidth={1.8} />

                    <span>{item.name}</span>
                  </button>
                );

              })}

            </div>

          ))}

        </div>

        <div className="sidebar-bottom">

          <div className="connection-box">

            <span
              className={`online-dot ${
                apiStatus === "error" ? "offline" : ""
              }`}
            />

            <div>
              <strong>Backend status</strong>

              <p>
                {apiStatus === "connected"
                  ? "API connected"
                  : apiStatus === "checking"
                  ? "Connecting..."
                  : "Connection failed"}
              </p>
            </div>

          </div>

          <div className="sidebar-footer">
            <span>PROGNOSML</span>
            <span>VERSION 1.0</span>
          </div>

        </div>

      </aside>

      {/* MAIN AREA */}

      <main className="main-area">

        {/* TOP NAVBAR */}

        <header className="topbar">

          <div className="topbar-left">

            <button
              className="menu-button"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              <Menu size={20} />
            </button>

            <div className="breadcrumb">
              <span>Workspace</span>
              <span>/</span>
              <strong>{activePage}</strong>
            </div>

          </div>

          <div className="topbar-right">

            <div className="search-box">
              <Search size={15} />

              <input placeholder="Search..." />

              <kbd>⌘ K</kbd>
            </div>

            <div className="topbar-divider" />

            <button className="notification-button">
              <Bell size={18} />
              <span />
            </button>

            <div className="profile">

              <div className="profile-avatar">P</div>

              <div className="profile-name">
                <strong>PrognosML</strong>
                <span>Project workspace</span>
              </div>

              <ChevronDown size={15} />

            </div>

          </div>

        </header>

        {/* DASHBOARD */}

        {activePage === "Dashboard" ? (

          <div className="dashboard-content">

            <div className="welcome-row">

              <div>

                <p className="eyebrow">
                  <span />
                  MACHINE HEALTH OVERVIEW
                </p>

                <h1>Equipment Performance & Health.</h1>

                <p className="welcome-description">
                  Here's what's happening across your predictive
                  maintenance workspace.
                </p>

              </div>

              <RecentActivity onNavigate={navigate} />

            </div>

            {/* METRIC CARDS */}

            <section className="metrics-grid">

              <MetricCard
                icon={Clock3}
                label="RUL DATASETS"
                value={datasets.length || "—"}
                note={
                  apiStatus === "connected"
                    ? "Fetched from backend"
                    : "Waiting for backend"
                }
                color="blue"
              />

              <MetricCard
                icon={ShieldCheck}
                label="RISK CATEGORIES"
                value="03"
                note="Low · Medium · High"
                color="peach"
              />

              <MetricCard
                icon={Activity}
                label="ML CAPABILITIES"
                value="05"
                note="Connected model endpoints"
                color="lavender"
              />

              <MetricCard
                icon={BrainCircuit}
                label="EXPLAINABILITY"
                value="SHAP"
                note="Feature contribution analysis"
                color="green"
              />

            </section>

            {/* CHARTS */}

            <section className="analytics-grid">

              <div className="dashboard-panel trend-panel">

                <div className="panel-header">

                  <div>
                    <h3>Equipment health overview</h3>
                    <p>Illustrative trend · Actual data integration pending</p>
                  </div>

                </div>

                <div className="chart-legend">

                  <span>
                    <i className="legend-blue" />
                    Current
                  </span>

                  <span>
                    <i className="legend-peach" />
                    Previous
                  </span>

                </div>

                <div className="line-chart">

                  <ResponsiveContainer width="100%" height="100%">

                    <AreaChart data={trendData}>

                      <defs>

                        <linearGradient
                          id="healthGradient"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >

                          <stop
                            offset="0%"
                            stopColor="#8DB9F0"
                            stopOpacity={0.25}
                          />

                          <stop
                            offset="100%"
                            stopColor="#8DB9F0"
                            stopOpacity={0}
                          />

                        </linearGradient>

                      </defs>

                      <CartesianGrid
                        stroke="#edf0f5"
                        vertical={false}
                      />

                      <XAxis
                        dataKey="day"
                        axisLine={false}
                        tickLine={false}
                      />

                      <YAxis
                        domain={[50, 100]}
                        axisLine={false}
                        tickLine={false}
                      />

                      <Tooltip />

                      <Area
                        type="monotone"
                        dataKey="health"
                        stroke="#75A5DE"
                        strokeWidth={2.5}
                        fill="url(#healthGradient)"
                      />

                      <Area
                        type="monotone"
                        dataKey="previous"
                        stroke="#F0B49C"
                        strokeWidth={2}
                        fill="transparent"
                        strokeDasharray="5 5"
                      />

                    </AreaChart>

                  </ResponsiveContainer>

                </div>

              </div>

              {/* BACKEND DATASET INFORMATION */}

              {/* PROJECT DATASET INFORMATION */}

<div className="dashboard-panel sensor-panel">

  <div className="panel-header">
    <div>
      <h3>Project Dataset Inventory</h3>
      <p>Data sources across PrognosML modules</p>
    </div>
    <Database size={17} />
  </div>

  <div className="dataset-results">

    {/* NASA C-MAPSS */}

    <div className="dataset-group">

      <div className="dataset-group-heading">
        <strong>NASA C-MAPSS</strong>
        <span>RUL & Failure Risk</span>
      </div>

      {apiStatus === "checking" && (
        <p>Loading C-MAPSS datasets...</p>
      )}

      {apiStatus === "error" && (
        <p className="api-error">{apiError}</p>
      )}

      {apiStatus === "connected" && datasets.map((dataset, index) => {

        const name = typeof dataset === "string"
          ? dataset
          : dataset.name || dataset.dataset;

        return (
          <div className="dataset-row" key={name || index}>
            <span className="dataset-number">
              {String(index + 1).padStart(2, "0")}
            </span>
            <strong>{name}</strong>
            <CircleCheck size={16} />
          </div>
        );
      })}

    </div>

    {/* IMS BEARING DATA */}

    <div className="dataset-group">

      <div className="dataset-group-heading">
        <strong>IMS BEARING DATA</strong>
        <span>Degradation & Anomaly Detection</span>
      </div>

      {["1st_test", "2nd_test", "3rd_test"].map((name, index) => (

        <div className="dataset-row" key={name}>
          <span className="dataset-number">
            {String(index + 1).padStart(2, "0")}
          </span>
          <strong>{name}</strong>
          <CircleCheck size={16} />
        </div>

      ))}

    </div>

    {/* CWRU BEARING DATA */}

    <div className="dataset-group">

      <div className="dataset-group-heading">
        <strong>CWRU BEARING DATA</strong>
        <span>Fault Diagnosis · XGBoost</span>
      </div>

      <div className="dataset-row">
        <span className="dataset-number">01</span>
        <strong>Bearing vibration signals</strong>
        <CircleCheck size={16} />
      </div>

      <p className="dataset-description">
        Classification: Normal, Ball, Inner Race and Outer Race.
      </p>

    </div>

  </div>

</div>

            </section>

            {/* LOWER SECTION */}

            <section className="lower-grid">

              <div className="dashboard-panel capability-panel">

                <div className="panel-header">

                  <div>
                    <h3>Predictive capabilities</h3>
                    <p>Explore the analytical modules</p>
                  </div>

                </div>

                {[
                  ["RUL Prediction", Clock3],
                  ["Failure Risk", ShieldCheck],
                  ["Degradation Forecast", TrendingUp],
                  ["Anomaly Detection", ScanSearch],
                  ["Fault Diagnosis", Cpu],
                ].map(([name, Icon]) => (

                  <button
                    className="capability-item"
                    key={name}
                    onClick={() => navigate(name)}
                  >

                    <div className="capability-icon blue">
                      <Icon size={18} />
                    </div>

                    <div className="capability-text">
                      <strong>{name}</strong>
                      <span>Open analysis module</span>
                    </div>

                    <ArrowRight size={16} />

                  </button>

                ))}

              </div>

              <div className="dashboard-panel status-panel">

                <div className="panel-header">

                  <div>
                    <h3>Project information</h3>
                    <p>Platform overview</p>
                  </div>

                  <Info size={17} />

                </div>

                <div className="status-illustration">

                  <div className="status-circle">
                    <Factory size={36} />
                  </div>

                </div>

                <div className="project-info">

                  <div>
                    <span>Project</span>
                    <strong>PrognosML</strong>
                  </div>

                  <div>
                    <span>System</span>
                    <strong>Predictive maintenance</strong>
                  </div>

                  <div>
                    <span>Backend</span>
                    <strong>FastAPI</strong>
                  </div>

                  <div>
                    <span>ML framework</span>
                    <strong>Python / Scikit-learn</strong>
                  </div>

                </div>

              </div>

            </section>

            <div className="dashboard-note">
              <CircleCheck size={15} />

              <span>
                Dataset information is fetched from the backend.
                Illustrative charts are not live sensor readings.
              </span>
            </div>

          </div>

        ) : (

          <ModulePage
            page={activePage}
            onBack={() => navigate("Dashboard")}
            datasets={datasets}
          />

        )}

      </main>

      {sidebarOpen && (
        <button
          className="mobile-overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

    </div>
  );
}


/* METRIC CARD */

function MetricCard({ icon: Icon, label, value, note, color }) {

  return (

    <div className="metric-card">

      <div className={`metric-icon ${color}`}>
        <Icon size={19} />
      </div>

      <span className="metric-label">{label}</span>

      <strong className="metric-value">{value}</strong>

      <div className="metric-note">
        <span className="metric-note-dot" />
        {note}
      </div>

    </div>

  );
}


/* MODULE PAGES */

function ModulePage({ page, onBack, datasets }) {

  if (page === "RUL Prediction") {
    return <RULPage datasets={datasets} />;
  }

  if (page === "Failure Risk") {
    return <FailureRisk />;
  }
  if (page === "Degradation Forecast") {
  return <DegradationForecast />;
}

if (page === "Anomaly Detection") {
  return <AnomalyDetection />;
}
if (page === "Fault Diagnosis") {
  return <FaultDiagnosis />;
}
if (page === "Maintenance & Alerts") {
  return <MaintenanceAlerts />;
}
if (page === "About & Models") {
  return <AboutModels />;
}
  return (
    <div className="module-page">
      <p className="eyebrow">
        <span /> PROGNOSML WORKSPACE
      </p>

      <h1>{page}</h1>

      <p>Machine learning analysis and model results.</p>

      <div className="module-preview">
        <div className="preview-icon">
          <Activity size={30} />
        </div>

        <h3>{page} workspace</h3>
        <p>This module will be connected next.</p>

        <button
          className="primary-button"
          onClick={onBack}
        >
          Return to dashboard
        </button>
      </div>
    </div>
  );
}

function RULPage({ datasets = [] }) {
  const [dataset, setDataset] = useState("FD001");
  const [engine, setEngine] = useState("1");
  const [engines, setEngines] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const isRUL = true;

  /* LOAD ENGINE LIST */

  useEffect(() => {

    if (!isRUL) return;

    async function loadEngines() {

      try {

        setError("");
        setResult(null);
        setEngines([]);

        const response = await fetch(
          `/api/rul/${encodeURIComponent(dataset)}/engines`
        );

        if (!response.ok) {
          throw new Error(
            `Engine API returned HTTP ${response.status}`
          );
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

        setEngine(
          ids.length ? String(ids[0]) : "1"
        );

      } catch (err) {

        setError(err.message);

      }

    }

    loadEngines();

  }, [dataset, isRUL]);


  /* RUN RUL PREDICTION */

  async function predictRUL(e) {

    e.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    try {

      const response = await fetch(
        `/api/rul/${encodeURIComponent(dataset)}/predict/${encodeURIComponent(engine)}`
      );

      const data = await response.json();

      if (!response.ok) {

        throw new Error(
          data.detail || `Prediction API returned HTTP ${response.status}`
        );

      }

      setResult(data);

    } catch (err) {

      setError(err.message);

    } finally {

      setLoading(false);

    }

  }


  /* OTHER MODULE PLACEHOLDERS */

  if (!isRUL) {

    return (

      <div className="module-page">

        <p className="eyebrow">
          <span /> PROGNOSML WORKSPACE
        </p>

        <h1>{page}</h1>

        <p>
          Machine learning analysis and model results for this module.
        </p>

        <div className="module-preview">

          <div className="preview-icon">
            <Activity size={30} />
          </div>

          <h3>{page} workspace</h3>

          <p>
            This module will be connected to its ML API next.
          </p>

          <button
            className="primary-button"
            onClick={onBack}
          >
            Return to dashboard <ArrowRight size={16} />
          </button>

        </div>

      </div>

    );

  }


  /* RUL PAGE */

  const predictedRUL =
    result?.predicted_rul ??
    result?.rul ??
    result?.remaining_useful_life;


  return (

    <div className="module-page">

      <p className="eyebrow">
        <span /> PREDICTIVE ANALYSIS / RUL
      </p>

      <h1>Remaining Useful Life</h1>

      <p>
        Estimate the remaining operational cycles of an engine
        using the trained machine learning model.
      </p>


      <div className="rul-workspace">

        <div className="dashboard-panel">

          <div className="panel-header">

            <div>
              <h3>Engine prediction</h3>
              <p>Select a dataset and engine to run the model.</p>
            </div>

            <Clock3 size={20} />

          </div>


          <form
            className="rul-form"
            onSubmit={predictRUL}
          >

            <label>

              Dataset

              <select
                value={dataset}
                onChange={e => {
                  setDataset(e.target.value);
                  setResult(null);
                }}
              >

                {(datasets.length
                  ? datasets.map(d =>
                      typeof d === "string"
                        ? d
                        : d.name || d.dataset
                    )
                  : ["FD001", "FD002", "FD003", "FD004"]
                ).map(d => (

                  <option key={d} value={d}>
                    {d}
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

              <Activity size={16} />

              {loading
                ? "Predicting..."
                : "Predict remaining life"}

            </button>

          </form>


          {error && (

            <div className="rul-error">

              <strong>Something went wrong</strong>

              <p>{error}</p>

            </div>

          )}


          {loading && (

            <div className="rul-loading">
              Running the trained RUL model...
            </div>

          )}

        </div>


        {/* RESULT */}

        {result && (

          <div className="rul-result">

            <div className="result-heading">

              <div className="result-icon">
                <Clock3 size={24} />
              </div>

              <div>

                <span className="mini-result-label">
                  MODEL PREDICTION
                </span>

                <h2>Prediction completed</h2>

              </div>

            </div>


            <div className="rul-number">

              {predictedRUL !== undefined &&
              predictedRUL !== null
                ? Number(predictedRUL).toFixed(2)
                : "—"}

              <span>cycles</span>

            </div>


            <p className="result-description">
              Estimated remaining useful life for Engine {engine}
              in dataset {dataset}.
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
                <span>Model status</span>
                <strong>Prediction received</strong>
              </div>

            </div>


            <details className="raw-result">

              <summary>
                View complete API response
              </summary>

              <pre>
                {JSON.stringify(result, null, 2)}
              </pre>

            </details>

          </div>

        )}

      </div>


      <div className="rul-information">

        <Info size={17} />

        <p>
          Predictions are generated using historical NASA C-MAPSS
          benchmark data and the trained RUL model. They are estimates,
          not live equipment measurements.
        </p>

      </div>

    </div>

  );

}


