import { useState } from "react";
import {
  Bell,
  AlertTriangle,
  CheckCircle,
  Clock,
  Wrench,
  ShieldCheck,
  ClipboardCheck,
  Activity,
  Info,
} from "lucide-react";

function MaintenanceAlerts() {
  const [activeFilter, setActiveFilter] = useState("All");
  const [reviewed, setReviewed] = useState([]);

  // Maintenance recommendations based on equipment condition.
  const recommendations = [
    {
      title: "Critical condition",
      priority: "Critical",
      description:
        "Equipment has crossed its critical degradation threshold.",
      actions: [
        "Inspect the equipment immediately.",
        "Check vibration and temperature readings.",
        "Evaluate whether controlled shutdown is necessary.",
      ],
    },
    {
      title: "Warning condition",
      priority: "Warning",
      description:
        "Equipment is approaching its warning threshold.",
      actions: [
        "Schedule a detailed equipment inspection.",
        "Monitor sensor readings more frequently.",
        "Prepare maintenance resources.",
      ],
    },
    {
      title: "Anomaly detected",
      priority: "Warning",
      description:
        "Unusual sensor behaviour requires investigation.",
      actions: [
        "Inspect the affected sensor readings.",
        "Compare recent measurements with historical behaviour.",
        "Check for possible mechanical abnormalities.",
      ],
    },
    {
      title: "Low remaining useful life",
      priority: "Critical",
      description:
        "The RUL model indicates limited remaining operational cycles.",
      actions: [
        "Review the latest RUL prediction.",
        "Assess equipment replacement requirements.",
        "Plan maintenance before the estimated end of useful life.",
      ],
    },
  ];

  const filteredRecommendations =
    activeFilter === "All"
      ? recommendations
      : recommendations.filter(
          item => item.priority === activeFilter
        );

  function toggleReviewed(title) {
    setReviewed(previous =>
      previous.includes(title)
        ? previous.filter(item => item !== title)
        : [...previous, title]
    );
  }

  return (
    <div className="module-page">

      <p className="eyebrow">
        <span /> INTELLIGENCE / MAINTENANCE
      </p>

      <h1>Maintenance & Alerts</h1>

      <p>
        Review equipment maintenance recommendations,
        understand alert priorities and plan preventive actions.
      </p>

      {/* OVERVIEW */}

      <section className="metrics-grid">

        <div className="metric-card">
          <div className="metric-icon blue">
            <Bell size={19} />
          </div>

          <span className="metric-label">
            TOTAL ALERT TYPES
          </span>

          <strong className="metric-value">04</strong>

          <span className="metric-note">
            Configured alert categories
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon peach">
            <AlertTriangle size={19} />
          </div>

          <span className="metric-label">
            CRITICAL PRIORITY
          </span>

          <strong className="metric-value">02</strong>

          <span className="metric-note">
            Maintenance rule categories
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon lavender">
            <ClipboardCheck size={19} />
          </div>

          <span className="metric-label">
            REVIEWED
          </span>

          <strong className="metric-value">
            {reviewed.length}
          </strong>

          <span className="metric-note">
            Recommendations reviewed in this session
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon blue">
            <Activity size={19} />
          </div>

          <span className="metric-label">
            MAINTENANCE SYSTEM
          </span>

          <strong className="metric-value">READY</strong>

          <span className="metric-note">
            Recommendation interface
          </span>
        </div>

      </section>

      {/* ALERT CENTER */}

      <section className="dashboard-panel">

        <div className="panel-header">

          <div>
            <h3>Maintenance recommendation center</h3>
            <p>
              Review recommended actions based on predictive
              maintenance model outputs.
            </p>
          </div>

          <Bell size={20} />

        </div>

        {/* FILTERS */}

        <div className="maintenance-filters">

          {["All", "Critical", "Warning"].map(filter => (

            <button
              key={filter}
              className={
                activeFilter === filter
                  ? "maintenance-filter active"
                  : "maintenance-filter"
              }
              onClick={() => setActiveFilter(filter)}
            >
              {filter}
            </button>

          ))}

        </div>

        {/* RECOMMENDATIONS */}

        <div className="maintenance-list">

          {filteredRecommendations.map(item => {

            const isReviewed = reviewed.includes(item.title);

            return (

              <div
                className="maintenance-item"
                key={item.title}
              >

                <div className="maintenance-item-heading">

                  <div className="maintenance-item-icon">
                    {item.priority === "Critical" ? (
                      <AlertTriangle size={20} />
                    ) : (
                      <Info size={20} />
                    )}
                  </div>

                  <div className="maintenance-item-title">

                    <h4>{item.title}</h4>

                    <span
                      className={
                        item.priority === "Critical"
                          ? "maintenance-badge critical"
                          : "maintenance-badge warning"
                      }
                    >
                      {item.priority} priority
                    </span>

                  </div>

                  <span className="maintenance-status">
                    {isReviewed ? "Reviewed" : "Pending review"}
                  </span>

                </div>

                <p className="maintenance-description">
                  {item.description}
                </p>

                <div className="maintenance-actions">

                  <strong>
                    <Wrench size={15} />
                    Recommended actions
                  </strong>

                  <ul>
                    {item.actions.map((action, index) => (
                      <li key={index}>{action}</li>
                    ))}
                  </ul>

                </div>

                <button
                  className="maintenance-review-button"
                  onClick={() => toggleReviewed(item.title)}
                >
                  <CheckCircle size={16} />

                  {isReviewed
                    ? "Mark as pending"
                    : "Mark as reviewed"}

                </button>

              </div>

            );

          })}

        </div>

      </section>

      {/* MAINTENANCE PLAYBOOK */}

      <section className="dashboard-panel">

        <div className="panel-header">

          <div>
            <h3>Preventive maintenance workflow</h3>
            <p>Suggested equipment maintenance process.</p>
          </div>

          <ShieldCheck size={20} />

        </div>

        <div className="maintenance-workflow">

          <div className="workflow-step">
            <span>01</span>
            <div>
              <strong>Monitor</strong>
              <p>Collect equipment sensor measurements.</p>
            </div>
          </div>

          <div className="workflow-step">
            <span>02</span>
            <div>
              <strong>Predict</strong>
              <p>Evaluate RUL, failure risk and anomalies.</p>
            </div>
          </div>

          <div className="workflow-step">
            <span>03</span>
            <div>
              <strong>Prioritize</strong>
              <p>Identify equipment requiring attention.</p>
            </div>
          </div>

          <div className="workflow-step">
            <span>04</span>
            <div>
              <strong>Maintain</strong>
              <p>Perform inspections and preventive maintenance.</p>
            </div>
          </div>

        </div>

      </section>

      <div className="rul-information">
        <Clock size={17} />
        <p>
          These are predefined maintenance recommendations,
          not live equipment alerts. Automatic alert generation
          and maintenance scheduling will require backend integration.
        </p>
      </div>

    </div>
  );
}

export default MaintenanceAlerts;