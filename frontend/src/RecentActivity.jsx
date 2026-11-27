import { useEffect, useState } from "react";

import {
  Clock3,
  ChevronDown,
  Trash2,
  ArrowUpRight,
} from "lucide-react";

import {
  getActivities,
  clearActivities,
} from "./activityTracker";

export default function RecentActivity({ onNavigate }) {
  const [open, setOpen] = useState(false);
  const [activities, setActivities] = useState(getActivities);

  useEffect(() => {
    const updateActivities = () => {
      setActivities(getActivities());
    };

    window.addEventListener(
      "prognosml-activity-updated",
      updateActivities
    );

    return () => {
      window.removeEventListener(
        "prognosml-activity-updated",
        updateActivities
      );
    };
  }, []);

  function formatTime(timestamp) {
    return new Date(timestamp).toLocaleString([], {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function handleClear() {
    clearActivities();
    setActivities([]);
  }

  return (
    <div className="recent-activity">

      <button
        className="recent-activity-trigger"
        onClick={() => setOpen(!open)}
      >
        <Clock3 size={15} />

        <span>Recent Activity</span>

        <ChevronDown
          size={14}
          className={open ? "rotated" : ""}
        />
      </button>

      {open && (
        <div className="recent-activity-menu">

          <div className="recent-activity-header">

            <div>
              <strong>Recent analyses</strong>
              <p>Your latest activity across PrognosML</p>
            </div>

            {activities.length > 0 && (
              <button
                onClick={handleClear}
                title="Clear history"
              >
                <Trash2 size={15} />
              </button>
            )}

          </div>

          {activities.length === 0 ? (

            <div className="activity-empty">
              <Clock3 size={25} />

              <strong>No recent activity</strong>

              <p>Your recent module visits and analyses will appear here.</p>
            </div>

          ) : (

            <div className="activity-list">

              {activities.map(item => (

                <button
                  className="activity-item"
                  key={item.id}
                  onClick={() => {
                    onNavigate(item.module);
                    setOpen(false);
                  }}
                >

                  <div className="activity-item-icon">
                    <Clock3 size={16} />
                  </div>

                  <div className="activity-item-content">

                    <strong>{item.module}</strong>

                    <span>
                      {item.details}
                      {item.dataset ? ` · ${item.dataset}` : ""}
                    </span>

                    <small>
                      {formatTime(item.timestamp)}
                    </small>

                  </div>

                  <ArrowUpRight size={15} />

                </button>

              ))}

            </div>

          )}

        </div>
      )}

    </div>
  );
}