import { trackActivity } from "./activityTracker";

function getModuleName(path) {
  if (path.includes("/rul/")) return "RUL Prediction";
  if (path.includes("/failure-risk/")) return "Failure Risk";
  if (path.includes("/degradation/")) return "Degradation Forecast";
  if (path.includes("/anomaly/")) return "Anomaly Detection";
  if (path.includes("/fault-diagnosis")) return "Fault Diagnosis";
  

  const parts = path.split("/").filter(Boolean);
  const name = parts[1] || "API Analysis";

  return name
    .split("-")
    .map(word => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function getActivityDetails(path, search) {
  const params = new URLSearchParams(search);

  const datasetMatch = path.match(/FD\d{3}/i);
  const dataset = datasetMatch ? datasetMatch[0].toUpperCase() : "";

  const engineMatch = path.match(/\/predict\/([^/]+)/);
  const engine = engineMatch ? engineMatch[1] : "";

  const filename = params.get("filename");

  let details = "Analysis completed";

  if (engine) {
    details = `Prediction completed · Engine ${engine}`;
  } else if (filename) {
    details = `Diagnosis completed · ${filename}`;
  } else if (dataset) {
    details = `Analysis completed · ${dataset}`;
  }

  return { details, dataset };
}

export function installActivityTracking() {
  if (window.__prognosActivityTrackingInstalled) return;

  window.__prognosActivityTrackingInstalled = true;

  const originalFetch = window.fetch.bind(window);

  window.fetch = async (...args) => {
    const response = await originalFetch(...args);

    try {
      const input = args[0];
      const url = new URL(
        typeof input === "string" ? input : input.url,
        window.location.origin
      );

      if (
        !response.ok ||
        !url.pathname.startsWith("/api/")
      ) {
        return response;
      }

      // Ignore requests that only load available data.
      if (
        url.pathname.endsWith("/datasets") ||
        url.pathname.endsWith("/engines")
      ) {
        return response;
      }

      const module = getModuleName(url.pathname);
      const { details, dataset } = getActivityDetails(
        url.pathname,
        url.search
      );

      trackActivity({
        module,
        details,
        dataset,
      });

    } catch (error) {
      console.error("Activity tracking error:", error);
    }

    return response;
  };
}