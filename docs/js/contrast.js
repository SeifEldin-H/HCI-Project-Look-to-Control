// Colour helpers for the high-contrast mode. WCAG: text needs 4.5:1 (AA) or 7:1 (AAA);
// the high-contrast mode aims for AAA (7:1) everywhere, and 3:1 for borders.

export function hexToRgb(hex) {
  const h = hex.replace("#", "");
  const full = h.length === 3 ? [...h].map((c) => c + c).join("") : h;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16));
}

/** Relative luminance (0 = black, 1 = white) as defined by WCAG 2. */
export function luminance([r, g, b]) {
  const lin = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

/** WCAG contrast ratio between two colours, 1 (identical) to 21 (black on white). Accepts #hex or [r,g,b]. */
export function contrastRatio(a, b) {
  const la = luminance(typeof a === "string" ? hexToRgb(a) : a), lb = luminance(typeof b === "string" ? hexToRgb(b) : b);
  const [hi, lo] = la >= lb ? [la, lb] : [lb, la];
  return (hi + 0.05) / (lo + 0.05);
}

// The calibration screen is drawn on a <canvas>, so CSS can't restyle it: it picks a palette here.
export const CALIBRATION_COLORS = {
  normal: {
    overlay: "#08101c", title: "#ffffff", hint: "#cfd8e3", note: "#9aa7b5", ok: "#88ddaa", warn: "#ff9966",
    target: "#ffeb3b", targetEdge: "#ffffff", targetDot: "#111111", ringWait: "#666666", ringFill: "#00ff88",
  },
  high: {
    overlay: "#000000", title: "#ffffff", hint: "#ffffff", note: "#ffffff", ok: "#00ff66", warn: "#ffd400",
    target: "#ffff00", targetEdge: "#ffffff", targetDot: "#000000", ringWait: "#ffffff", ringFill: "#00ff66",
  },
};
