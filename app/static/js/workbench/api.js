// Talks to POST /api/detect.
const API_URL = "/api/detect";

export async function detect(blob, filename, signal) {
  const form = new FormData();
  form.append("file", blob, filename);
  let response;
  try {
    response = await fetch(API_URL, { method: "POST", body: form, signal });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error("Couldn't reach the server. Check that the app is still running, then try again.");
  }
  let payload = null;
  try { payload = await response.json(); } catch { /* an HTML error page, not JSON */ }
  if (!response.ok || !payload || payload.ok !== true) {
    throw new Error((payload && payload.error) || `The server answered with an error (${response.status}). Try again.`);
  }
  return payload;
}
