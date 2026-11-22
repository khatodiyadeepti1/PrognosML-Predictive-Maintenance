import {
  Activity,
  BrainCircuit,
  Database,
  Cpu,
  Clock3,
  ShieldCheck,
  TrendingUp,
  ScanSearch,
  Wrench,
  Code2,
  Layers,
  Microscope
} from "lucide-react";

function AboutModels() {
  const models = [
    {
      name: "Remaining Useful Life Prediction",
      algorithm: "Random Forest Regressor",
      purpose: "Estimates the remaining operational life of industrial equipment.",
      icon: Clock3,
      dataset: "NASA C-MAPSS"
    },
    {
      name: "Failure Risk Assessment",
      algorithm: "Machine Learning Classifier",
      purpose: "Classifies equipment failure risk into Low, Medium and High categories.",
      icon: ShieldCheck,
      dataset: "NASA C-MAPSS"
    },
    {
      name: "Degradation Forecasting",
      algorithm: "Time-Series Forecasting",
      purpose: "Estimates future equipment degradation using historical vibration measurements.",
      icon: TrendingUp,
      dataset: "IMS Bearing Dataset"
    },
    {
      name: "Anomaly Detection",
      algorithm: "Statistical Anomaly Detection",
      purpose: "Identifies unusual patterns in equipment sensor measurements.",
      icon: ScanSearch,
      dataset: "IMS Bearing Dataset"
    },
    {
      name: "Fault Diagnosis",
      algorithm: "XGBoost Classifier",
      purpose: "Classifies mechanical conditions using vibration signal characteristics.",
      icon: Cpu,
      dataset: "CWRU Bearing Dataset"
    }
  ];

  const technologies = [
    ["Python", "Machine learning and backend development"],
    ["Scikit-learn", "Model training and evaluation"],
    ["XGBoost", "Fault classification"],
    ["FastAPI", "Backend API development"],
    ["React.js", "Frontend development"],
    ["Vite", "Frontend development environment"],
    ["Recharts", "Data visualization"],
    ["SHAP", "Model explainability"]
  ];

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> PROJECT / ABOUT PROGNOSML
      </p>

      <h1>About PrognosML</h1>

      <p>
        A machine learning-based predictive maintenance and
        fault diagnosis system designed to identify equipment
        degradation, estimate remaining useful life and support
        intelligent maintenance decisions.
      </p>

      {/* PROJECT OVERVIEW */}

      <section className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>Project overview</h3>
            <p>Understanding the purpose of PrognosML.</p>
          </div>
          <Activity size={21} />
        </div>

        <p>
          Traditional maintenance strategies often depend on
          fixed schedules or reactive repairs. These approaches
          can lead to unexpected equipment breakdowns,
          production downtime and increased maintenance costs.
        </p>

        <p>
          PrognosML uses machine learning and historical
          equipment sensor data to analyse machine health,
          identify abnormal behaviour and estimate potential
          equipment failures.
        </p>

        <div className="result-metadata">

          <div>
            <span>Project category</span>
            <strong>Artificial Intelligence / ML</strong>
          </div>

          <div>
            <span>Application</span>
            <strong>Industrial Maintenance</strong>
          </div>

          <div>
            <span>System type</span>
            <strong>Predictive Analytics</strong>
          </div>

        </div>

      </section>

      {/* ML MODELS */}

      <div className="about-section-heading">
        <div>
          <p className="eyebrow">MACHINE LEARNING</p>
          <h2>Models & Capabilities</h2>
          <p>Five analytical capabilities powering PrognosML.</p>
        </div>
        <BrainCircuit size={27} />
      </div>

      <section className="about-model-grid">

        {models.map((model, index) => {
          const Icon = model.icon;

          return (
            <div className="dashboard-panel about-model-card" key={model.name}>

              <div className="about-model-icon">
                <Icon size={21} />
              </div>

              <span className="mini-result-label">
                MODEL 0{index + 1}
              </span>

              <h3>{model.name}</h3>

              <p>{model.purpose}</p>

              <div className="about-model-details">
                <span>Algorithm</span>
                <strong>{model.algorithm}</strong>
              </div>

              <div className="about-model-details">
                <span>Dataset</span>
                <strong>{model.dataset}</strong>
              </div>

            </div>
          );
        })}

      </section>

      {/* DATASETS */}

      <section className="dashboard-panel about-dataset-panel">

        <div className="panel-header">
          <div>
            <h3>Datasets used</h3>
            <p>Benchmark datasets used for model development.</p>
          </div>
          <Database size={21} />
        </div>

        <div className="about-dataset-row">
          <div className="about-dataset-icon">
            <Database size={20} />
          </div>
          <div>
            <strong>NASA C-MAPSS</strong>
            <p>Engine degradation and remaining useful life prediction.</p>
          </div>
        </div>

        <div className="about-dataset-row">
          <div className="about-dataset-icon">
            <Activity size={20} />
          </div>
          <div>
            <strong>IMS Bearing Dataset</strong>
            <p>Bearing vibration measurements for degradation and anomaly analysis.</p>
          </div>
        </div>

        <div className="about-dataset-row">
          <div className="about-dataset-icon">
            <Microscope size={20} />
          </div>
          <div>
            <strong>CWRU Bearing Dataset</strong>
            <p>Vibration signals for mechanical fault classification.</p>
          </div>
        </div>

      </section>

      {/* TECHNOLOGIES */}

      <section className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>Technology stack</h3>
            <p>Tools and frameworks used in the project.</p>
          </div>
          <Code2 size={21} />
        </div>

        <div className="about-tech-grid">

          {technologies.map(([name, description]) => (
            <div className="about-tech-item" key={name}>
              <div className="about-tech-icon">
                <Layers size={18} />
              </div>

              <div>
                <strong>{name}</strong>
                <p>{description}</p>
              </div>
            </div>
          ))}

        </div>

      </section>

      {/* SYSTEM ARCHITECTURE */}

      <section className="dashboard-panel">

        <div className="panel-header">
          <div>
            <h3>System architecture</h3>
            <p>How the PrognosML components work together.</p>
          </div>
          <Cpu size={21} />
        </div>

        <div className="about-architecture">

          <div className="architecture-step">
            <Database size={23} />
            <strong>Historical datasets</strong>
            <span>NASA C-MAPSS, IMS and CWRU</span>
          </div>

          <div className="architecture-arrow">↓</div>

          <div className="architecture-step">
            <Activity size={23} />
            <strong>Data processing</strong>
            <span>Cleaning, preprocessing and feature extraction</span>
          </div>

          <div className="architecture-arrow">↓</div>

          <div className="architecture-step">
            <BrainCircuit size={23} />
            <strong>Machine learning models</strong>
            <span>Prediction, classification and anomaly analysis</span>
          </div>

          <div className="architecture-arrow">↓</div>

          <div className="architecture-step">
            <Cpu size={23} />
            <strong>FastAPI backend</strong>
            <span>Model inference and API communication</span>
          </div>

          <div className="architecture-arrow">↓</div>

          <div className="architecture-step">
            <Layers size={23} />
            <strong>React frontend</strong>
            <span>Interactive dashboards and analytical results</span>
          </div>

        </div>

      </section>

      <div className="rul-information">
        <Activity size={17} />
        <p>
          PrognosML is a benchmark-data-based predictive
          maintenance platform. Its predictions are estimates
          and should not replace physical equipment inspections.
        </p>
      </div>

    </div>
  );
}

export default AboutModels;