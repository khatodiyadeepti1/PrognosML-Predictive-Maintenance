const STORAGE_KEY = "prognosml_recent_activity";
const MAX_ACTIVITIES = 15;

export function getActivities() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
  } catch {
    return [];
  }
}

export function trackActivity(activity) {
  const newActivity = {
    id: crypto.randomUUID(),
    module: activity.module,
    details: activity.details,
    dataset: activity.dataset || "",
    timestamp: new Date().toISOString(),
  };

  const activities = getActivities();

  const updatedActivities = [
    newActivity,
    ...activities,
  ].slice(0, MAX_ACTIVITIES);

  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(updatedActivities)
  );

  window.dispatchEvent(
    new Event("prognosml-activity-updated")
  );
}

export function clearActivities() {
  localStorage.removeItem(STORAGE_KEY);

  window.dispatchEvent(
    new Event("prognosml-activity-updated")
  );
}