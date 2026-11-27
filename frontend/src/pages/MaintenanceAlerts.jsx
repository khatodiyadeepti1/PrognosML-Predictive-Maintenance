import { useMemo, useState } from "react";
import {
  Bell,
  AlertTriangle,
  ClipboardCheck,
  Activity,
  Info,
  Wrench,
  Clock,
  CheckCircle2,
  Circle,
  ShieldAlert,
} from "lucide-react";
import "./MaintenanceAlerts.css";

const initialAlerts = [
  {
    id: 1,
    title: "Critical condition",
    priority: "Critical",
    description: "Equipment has crossed its critical degradation threshold.",
    actions: [
      "Inspect the equipment immediately.",
      "Check vibration and temperature readings.",
      "Evaluate whether controlled shutdown is necessary.",
    ],
  },
  {
    id: 2,
    title: "Warning condition",
    priority: "Warning",
    description: "Equipment is approaching its warning threshold.",
    actions: [
      "Schedule a detailed equipment inspection.",
      "Monitor sensor readings more frequently.",
      "Prepare maintenance resources.",
    ],
  },
  {
    id: 3,
    title: "Anomaly detected",
    priority: "Warning",
    description: "Unusual sensor behaviour requires investigation.",
    actions: [
      "Inspect the affected sensor readings.",
      "Compare recent measurements with historical behaviour.",
      "Check for possible mechanical abnormalities.",
    ],
  },
  {
    id: 4,
    title: "Low remaining useful life",
    priority: "Critical",
    description: "The RUL model indicates limited remaining operational cycles.",
    actions: [
      "Review the latest RUL prediction.",
      "Assess equipment replacement requirements.",
      "Plan maintenance before the estimated end of useful life.",
    ],
  },
];

const workflow = [
  {
    number: "01",
    title: "Monitor",
    description: "Collect equipment sensor measurements.",
    icon: Activity,
  },
  {
    number: "02",
    title: "Predict",
    description: "Evaluate RUL, failure risk and anomalies.",
    icon: Bell,
  },
  {
    number: "03",
    title: "Prioritize",
    description: "Identify equipment requiring attention.",
    icon: ShieldAlert,
  },
  {
    number: "04",
    title: "Maintain",
    description: "Perform inspections and preventive maintenance.",
    icon: Wrench,
  },
];

export default function MaintenanceAlerts() {
  const [alerts, setAlerts] = useState(() => {
    try {
      const saved = localStorage.getItem("prognosml-reviewed-alerts");
      return initialAlerts.map((alert) => ({
        ...alert,
        reviewed: saved ? JSON.parse(saved).includes(alert.id) : false,
      }));
    } catch {
      return initialAlerts.map((alert) => ({
        ...alert,
        reviewed: false,
      }));
    }
  });

  const [filter, setFilter] = useState("All");

  function updateAlert(id, field, value) {
    setAlerts((previous) => {
      const updated = previous.map((alert) =>
        alert.id === id ? { ...alert, [field]: value } : alert
      );

      const reviewedIds = updated
        .filter((alert) => alert.reviewed)
        .map((alert) => alert.id);

      localStorage.setItem(
        "prognosml-reviewed-alerts",
        JSON.stringify(reviewedIds)
      );

      return updated;
    });
  }

  const reviewedCount = alerts.filter((alert) => alert.reviewed).length;
  const criticalCount = alerts.filter(
    (alert) => alert.priority === "Critical"
  ).length;

  const filteredAlerts = useMemo(() => {
    if (filter === "All") return alerts;
    if (filter === "Reviewed") return alerts.filter((a) => a.reviewed);
    if (filter === "Unreviewed") return alerts.filter((a) => !a.reviewed);

    return alerts.filter((a) => a.priority === filter);
  }, [alerts, filter]);

  const metrics = [
    {
      title: "Total alert types",
      value: String(alerts.length).padStart(2, "0"),
      subtitle: "Configured recommendation categories",
      icon: Bell,
      color: "blue",
    },
    {
      title: "Critical priority",
      value: String(criticalCount).padStart(2, "0"),
      subtitle: "High-priority recommendations",
      icon: AlertTriangle,
      color: "orange",
    },
    {
      title: "Reviewed",
      value: String(reviewedCount),
      subtitle: "Recommendations reviewed in this session",
      icon: ClipboardCheck,
      color: "purple",
    },
    {
      title: "Maintenance system",
      value: "READY",
      subtitle: "Recommendation interface",
      icon: Activity,
      color: "green",
    },
  ];

  return (
    <div className="maintenance-page">
      <div className="maintenance-heading">
        <p className="maintenance-eyebrow">INTELLIGENCE / MAINTENANCE</p>
        <h1>Maintenance & Alerts</h1>
        <p>
          Review equipment maintenance recommendations, understand alert
          priorities and plan preventive actions.
        </p>
      </div>

      <section className="maintenance-metrics">
        {metrics.map((metric) => {
          const Icon = metric.icon;

          return (
            <div className="maintenance-metric" key={metric.title}>
              <div className={`maintenance-metric-icon ${metric.color}`}>
                <Icon size={19} />
              </div>

              <span>{metric.title}</span>
              <strong>{metric.value}</strong>
              <small>{metric.subtitle}</small>
            </div>
          );
        })}
      </section>

      <section className="maintenance-section">
        <div className="maintenance-section-heading">
          <div>
            <h2>Maintenance recommendation center</h2>
            <p>
              Review predefined recommendations for predictive maintenance.
            </p>
          </div>

          <span className="recommendation-count">
            {filteredAlerts.length} recommendations
          </span>
        </div>

        <div className="maintenance-filters">
          {["All", "Critical", "Warning", "Reviewed", "Unreviewed"].map(
            (item) => (
              <button
                key={item}
                className={filter === item ? "selected" : ""}
                onClick={() => setFilter(item)}
              >
                {item}
              </button>
            )
          )}
        </div>

        <div className="maintenance-alert-grid">
          {filteredAlerts.map((alert) => (
            <article
              className={`maintenance-alert-card ${
                alert.priority.toLowerCase()
              }`}
              key={alert.id}
            >
              <div className="maintenance-alert-top">
                <div className="maintenance-alert-icon">
                  {alert.priority === "Critical" ? (
                    <AlertTriangle size={21} />
                  ) : (
                    <Info size={21} />
                  )}
                </div>

                <span className={`maintenance-badge ${alert.priority.toLowerCase()}`}>
                  {alert.priority}
                </span>
              </div>

              <h3>{alert.title}</h3>

              <div className="maintenance-alert-status">
                {alert.reviewed ? (
                  <>
                    <CheckCircle2 size={14} />
                    Reviewed
                  </>
                ) : (
                  <>
                    <Clock size={14} />
                    Pending review
                  </>
                )}
              </div>

              <p className="maintenance-alert-description">
                {alert.description}
              </p>

              <div className="maintenance-actions">
                <h4>
                  <Wrench size={15} />
                  Recommended actions
                </h4>

                <ul>
                  {alert.actions.map((action) => (
                    <li key={action}>{action}</li>
                  ))}
                </ul>
              </div>

              <button
                className={`maintenance-review-button ${
                  alert.reviewed ? "reviewed" : ""
                }`}
                onClick={() =>
                  updateAlert(alert.id, "reviewed", !alert.reviewed)
                }
              >
                {alert.reviewed ? (
                  <>
                    <CheckCircle2 size={15} />
                    Reviewed
                  </>
                ) : (
                  <>
                    <Circle size={15} />
                    Mark as reviewed
                  </>
                )}
              </button>
            </article>
          ))}

          {filteredAlerts.length === 0 && (
            <div className="maintenance-empty">
              <ClipboardCheck size={28} />
              <h3>No recommendations found</h3>
              <p>There are no alerts matching this filter.</p>
            </div>
          )}
        </div>
      </section>

      <section className="maintenance-workflow">
        <div className="maintenance-section-heading">
          <div>
            <h2>Preventive maintenance workflow</h2>
            <p>Suggested equipment maintenance process.</p>
          </div>
        </div>

        <div className="maintenance-workflow-grid">
          {workflow.map((step, index) => {
            const Icon = step.icon;

            return (
              <div className="maintenance-workflow-step" key={step.number}>
                <div className="workflow-step-top">
                  <span>{step.number}</span>
                  <Icon size={21} />
                </div>

                <h3>{step.title}</h3>
                <p>{step.description}</p>

                {index !== workflow.length - 1 && (
                  <div className="workflow-connector" />
                )}
              </div>
            );
          })}
        </div>
      </section>

      <div className="maintenance-disclaimer">
        <Info size={16} />
        <p>
          These are predefined maintenance recommendations, not live equipment
          alerts. Model outputs should be reviewed by qualified personnel
          before maintenance decisions are made.
        </p>
      </div>
    </div>
  );
}