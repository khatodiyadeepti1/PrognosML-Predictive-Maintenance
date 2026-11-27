import React from "react";
import {
  Activity,
  BrainCircuit,
  Clock,
  ShieldCheck,
  TrendingUp,
  ScanSearch,
  Cpu,
  Database,
  Layers,
  Code2,
  Server,
  Monitor,
  Workflow,
  AlertTriangle,
  Wrench,
  CheckCircle2,
  Gauge,
  Settings,
} from "lucide-react";

import "./AboutModels.css";

const models = [
  {
    number: "01",
    title: "Remaining Useful Life Prediction",
    description:
      "Estimates the remaining operating cycles of turbofan engines using historical sensor measurements.",
    algorithm: "Random Forest Regressor",
    dataset: "NASA C-MAPSS FD001–FD004",
    icon: Clock,
    color: "blue",
    type: "Regression",
  },
  {
    number: "02",
    title: "Failure Risk Assessment",
    description:
      "Classifies engine failure risk into Low, Medium and High categories using engine-level features.",
    algorithm: "Random Forest Classifier",
    dataset: "NASA C-MAPSS FD001–FD004, IMS Bearing Dataset, CWRU Bearing Dataset",
    icon: ShieldCheck,
    color: "purple",
    type: "Classification",
  },
  {
    number: "03",
    title: "Degradation Forecasting",
    description:
      "Analyses bearing condition indicators using RMS measurements, baseline comparisons and short-horizon forecasting.",
    algorithm: "Moving Average and Persistence",
    dataset: "NASA C-MAPSS FD001–FD004, IMS Bearing Dataset, CWRU Bearing Dataset",
    icon: TrendingUp,
    color: "green",
    type: "Signal Analysis",
  },
  {
    number: "04",
    title: "Anomaly Detection",
    description:
      "Identifies unusual RMS readings and signal behaviour that may require further equipment inspection.",
    algorithm: "Statistical RMS-based Analysis",
    dataset: "NASA C-MAPSS FD001–FD004, IMS Bearing Dataset, CWRU Bearing Dataset",
    icon: ScanSearch,
    color: "orange",
    type: "Anomaly Analysis",
  },
  {
    number: "05",
    title: "Fault Diagnosis",
    description:
      "Classifies bearing vibration signals into Normal, Ball, Inner Race and Outer Race conditions.",
    algorithm: "XGBoost Classifier",
    dataset:"NASA C-MAPSS FD001–FD004, IMS Bearing Dataset, CWRU Bearing Dataset",
    icon: Cpu,
    color: "blue",
    type: "Classification",
  },
];

const datasets = [
  {
    name: "NASA C-MAPSS",
    subtitle: "Turbofan Engine Degradation Dataset",
    description:
      "Contains simulated run-to-failure engine trajectories with operating settings and sensor measurements.",
    applications: "RUL Prediction and Failure Risk Assessment",
    icon: Database,
  },
  {
    name: "IMS Bearing Dataset",
    subtitle: "Intelligent Maintenance Systems",
    description:
      "Contains bearing vibration recordings used for condition monitoring and RMS-based signal analysis.",
    applications: "Degradation Forecasting and Anomaly Detection",
    icon: Activity,
  },
  {
    name: "CWRU Bearing Dataset",
    subtitle: "Case Western Reserve University",
    description:
      "Contains labelled bearing vibration signals used to train and evaluate fault classification.",
    applications: "Bearing Fault Diagnosis",
    icon: ScanSearch,
  },
];

const technologies = [
  {
    name: "Python",
    description: "Model development and backend programming",
  },
  {
    name: "Pandas",
    description: "Dataset loading and data manipulation",
  },
  {
    name: "NumPy",
    description: "Numerical computation and signal processing",
  },
  {
    name: "Scikit-learn",
    description: "Random Forest models and model evaluation",
  },
  {
    name: "XGBoost",
    description: "Bearing fault classification",
  },
  {
    name: "FastAPI",
    description: "Backend API development",
  },
  {
    name: "Uvicorn",
    description: "Backend application server",
  },
  {
    name: "React.js",
    description: "Frontend application development",
  },
  {
    name: "Vite",
    description: "Frontend development environment",
  },
  {
    name: "JavaScript",
    description: "Frontend functionality",
  },
  {
    name: "CSS",
    description: "Interface styling and responsive layouts",
  },
  {
    name: "Recharts",
    description: "Dashboard data visualization",
  },
];

const architecture = [
  {
    number: "01",
    title: "Historical Datasets",
    description:
      "NASA C-MAPSS, IMS Bearing and CWRU Bearing data.",
    icon: Database,
  },
  {
    number: "02",
    title: "Data Processing",
    description:
      "Data cleaning, preprocessing, validation and feature extraction.",
    icon: Activity,
  },
  {
    number: "03",
    title: "Machine Learning & Analysis",
    description:
      "Random Forest, XGBoost and statistical signal analysis.",
    icon: BrainCircuit,
  },
  {
    number: "04",
    title: "FastAPI Backend",
    description:
      "Dataset selection, request handling and model inference endpoints.",
    icon: Server,
  },
  {
    number: "05",
    title: "React Frontend",
    description:
      "Interactive dashboards, predictions and analytical results.",
    icon: Monitor,
  },
];

const limitations = [
  "The application uses historical benchmark datasets rather than live industrial sensor streams.",
  "IMS degradation forecasting uses baseline methods such as moving average and persistence.",
  "Anomaly detection thresholds require further calibration and validation.",
  "Maintenance recommendations are predefined and are not automatically generated from live model predictions.",
  "Model outputs are decision-support indicators and require engineering review.",
  "Performance on benchmark datasets does not guarantee generalisation to unseen industrial equipment.",
];

function SectionHeading({ eyebrow, title, description, icon: Icon }) {
  return (
    <div className="about-section-heading">
      <div>
        <span className="about-eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>

      {Icon && (
        <div className="about-section-icon">
          <Icon size={21} />
        </div>
      )}
    </div>
  );
}

function AboutModels() {
  return (
    <div className="about-models-page">

      {/* PAGE HEADER */}

      <header className="about-page-header">
        <span className="about-eyebrow">
          PROJECT / ABOUT PROGNOSML
        </span>

        <h1>About PrognosML</h1>

        <p>
          A machine-learning-based predictive maintenance and fault
          diagnosis system designed to analyse equipment degradation,
          estimate remaining useful life and support intelligent
          maintenance decisions.
        </p>
      </header>


      {/* PROJECT OVERVIEW */}

      <section className="about-overview-card">

        <div className="about-card-heading">
          <div>
            <h3>Project Overview</h3>
            <p>Understanding the purpose of PrognosML.</p>
          </div>

          <Activity size={21} />
        </div>

        <div className="about-overview-content">
          <h4>Predictive Maintenance & Fault Diagnosis</h4>

          <p>
            Traditional maintenance strategies often depend on fixed
            schedules or reactive repairs. These approaches can lead to
            unexpected equipment breakdowns, production downtime and
            increased maintenance costs.
          </p>

          <p>
            PrognosML uses machine learning and historical equipment
            sensor data to analyse machine health, estimate remaining
            useful life, classify failure risk, identify abnormal
            behaviour and diagnose potential bearing faults.
          </p>
        </div>

        <div className="about-overview-meta">

          <div>
            <span>Project Category</span>
            <strong>Artificial Intelligence / Machine Learning</strong>
          </div>

          <div>
            <span>Application</span>
            <strong>Industrial Predictive Maintenance</strong>
          </div>

          <div>
            <span>System Type</span>
            <strong>Data-driven Predictive Analytics</strong>
          </div>

        </div>
      </section>


      {/* MODELS */}

      <section className="about-section">

        <SectionHeading
          eyebrow="MACHINE LEARNING"
          title="Models & Capabilities"
          description="Five analytical capabilities powering PrognosML."
          icon={BrainCircuit}
        />

        <div className="about-model-grid">

          {models.map((model) => {
            const Icon = model.icon;

            return (
              <article
                className="about-model-card"
                key={model.number}
              >

                <div className={`about-icon-box ${model.color}`}>
                  <Icon size={20} />
                </div>

                <div className="about-model-number">
                  MODEL {model.number}
                </div>

                <h3>{model.title}</h3>

                <p className="about-model-description">
                  {model.description}
                </p>

                <span className="about-model-type">
                  {model.type}
                </span>

                <div className="about-model-details">

                  <div>
                    <span>Algorithm / Method</span>
                    <strong>{model.algorithm}</strong>
                  </div>

                  <div>
                    <span>Dataset</span>
                    <strong>{model.dataset}</strong>
                  </div>

                </div>

              </article>
            );
          })}

        </div>
      </section>



      {/* DATASETS */}

      <section className="about-section">

        <SectionHeading
          eyebrow="DATA SOURCES"
          title="Datasets Used"
          description="Benchmark datasets used for model development, analysis and evaluation."
          icon={Database}
        />

        <div className="about-dataset-card">

          {datasets.map((dataset) => {
            const Icon = dataset.icon;

            return (
              <div className="about-dataset-row" key={dataset.name}>

                <div className="about-icon-box blue">
                  <Icon size={19} />
                </div>

                <div className="about-dataset-info">
                  <h4>{dataset.name}</h4>
                  <span>{dataset.subtitle}</span>
                  <p>{dataset.description}</p>
                  <small>
                    <strong>Applications:</strong> {dataset.applications}
                  </small>
                </div>

              </div>
            );
          })}

        </div>
      </section>


      {/* TECHNOLOGY STACK */}

      <section className="about-section">

        <SectionHeading
          eyebrow="DEVELOPMENT"
          title="Technology Stack"
          description="Tools and frameworks used to develop PrognosML."
          icon={Code2}
        />

        <div className="about-tech-card">

          <div className="about-tech-grid">

            {technologies.map((technology) => (
              <div className="about-tech-item" key={technology.name}>

                <div className="about-icon-box blue">
                  <Layers size={17} />
                </div>

                <div>
                  <h4>{technology.name}</h4>
                  <p>{technology.description}</p>
                </div>

              </div>
            ))}

          </div>
        </div>
      </section>


      {/* SYSTEM ARCHITECTURE */}

      <section className="about-section">

        <SectionHeading
          eyebrow="TECHNICAL DESIGN"
          title="System Architecture"
          description="How the PrognosML components work together."
          icon={Settings}
        />

        <div className="about-architecture-card">

          <div className="about-architecture-flow">

            {architecture.map((step, index) => {
              const Icon = step.icon;

              return (
                <React.Fragment key={step.number}>

                  <div className="about-architecture-step">

                    <div className="about-architecture-icon">
                      <Icon size={21} />
                    </div>

                    <span>STEP {step.number}</span>

                    <h4>{step.title}</h4>

                    <p>{step.description}</p>

                  </div>

                  {index !== architecture.length - 1 && (
                    <div className="about-architecture-arrow">
                      ↓
                    </div>
                  )}

                </React.Fragment>
              );
            })}

          </div>
        </div>
      </section>


      {/* APPLICATION MODULES */}

      <section className="about-section">

        <SectionHeading
          eyebrow="APPLICATION"
          title="Application Modules"
          description="Main functional areas available in the PrognosML web application."
          icon={Workflow}
        />

        <div className="about-module-grid">

          {[
            ["Home", "Project introduction and application entry point."],
            ["Dashboard", "Overview of analytical results and equipment indicators."],
            ["RUL Prediction", "Remaining useful life estimation for selected engines."],
            ["Failure Risk", "Low, Medium and High engine risk classification."],
            ["Degradation Forecast", "IMS bearing condition indicators and trend summaries."],
            ["Anomaly Detection", "Identification of unusual bearing signal behaviour."],
            ["Fault Diagnosis", "Classification of bearing vibration conditions."],
            ["Maintenance & Alerts", "Predefined maintenance recommendations and review tracking."],
            ["About & Models", "Project information, datasets, technologies and architecture."],
          ].map(([name, description]) => (
            <div className="about-module-item" key={name}>

              <CheckCircle2 size={17} />

              <div>
                <h4>{name}</h4>
                <p>{description}</p>
              </div>

            </div>
          ))}

        </div>
      </section>


      {/* MAINTENANCE WORKFLOW */}

      <section className="about-section">

        <SectionHeading
          eyebrow="DECISION SUPPORT"
          title="Predictive Maintenance Workflow"
          description="The general process followed by the application."
          icon={Wrench}
        />

        <div className="about-process-grid">

          <div>
            <span>01</span>
            <Activity size={21} />
            <h4>Monitor</h4>
            <p>Analyse historical equipment sensor measurements.</p>
          </div>

          <div>
            <span>02</span>
            <Gauge size={21} />
            <h4>Predict</h4>
            <p>Estimate RUL, classify failure risk and analyse anomalies.</p>
          </div>

          <div>
            <span>03</span>
            <AlertTriangle size={21} />
            <h4>Prioritize</h4>
            <p>Identify conditions that may require further attention.</p>
          </div>

          <div>
            <span>04</span>
            <Wrench size={21} />
            <h4>Maintain</h4>
            <p>Support inspection and preventive maintenance planning.</p>
          </div>

        </div>
      </section>


      {/* PROJECT SCOPE AND LIMITATIONS */}

      <section className="about-section">

        <SectionHeading
          eyebrow="TRANSPARENCY"
          title="Project Scope & Limitations"
          description="Important considerations when interpreting PrognosML outputs."
          icon={ShieldCheck}
        />

        <div className="about-limitations-card">

          {limitations.map((item, index) => (
            <div className="about-limitation-item" key={index}>
              <AlertTriangle size={17} />
              <p>{item}</p>
            </div>
          ))}

        </div>
      </section>


      {/* FOOTER */}

      <footer className="about-footer">

        <Activity size={17} />

        <p>
          PrognosML is a benchmark-data-based predictive maintenance
          prototype. Its predictions and analytical outputs support
          decision-making and should not replace professional equipment
          inspections or engineering judgement.
        </p>

      </footer>

    </div>
  );
}

export default AboutModels;