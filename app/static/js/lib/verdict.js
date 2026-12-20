// Verdict vocabulary shared by the analyzer, the gauge and the threshold explorer.
export const VERDICT_TEXT = { fake: "Likely fake", real: "Likely real", uncertain: "Inconclusive", no_face: "No face found" };
export const FACE_TEXT = { fake: "Fake", real: "Real", uncertain: "Unsure" };

export const VERDICT_BLURB = {
  idle: "Add an image or start the camera and the result appears here.",
  scanning: "Scanning every face…",
  fake: "Strong signs of manipulation. Treat this as a clue, not proof.",
  real: "No strong signs of manipulation found. That isn't a guarantee.",
  uncertain: "Too close to call. Try a clearer, better-lit photo.",
  no_face: "No face found. Try a sharper, front-facing photo where the face is clearly visible.",
};

/** Mirrors deepfake.pipeline.classify_probability so live results can be smoothed client-side. */
export function verdictFor(p, threshold, band) {
  if (p >= threshold + band) return "fake";
  if (p <= threshold - band) return "real";
  return "uncertain";
}
