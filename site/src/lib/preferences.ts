import { useEffect, useState } from "react";

// Display preferences, saved in this browser only. index.html applies the same
// attributes before the first paint (keep the two in step), so a dark-mode
// visitor never sees a white flash.
export type Theme = "light" | "dark" | "system";
export type TextSize = "default" | "large" | "larger";

export interface Preferences {
  theme: Theme;
  textSize: TextSize;
  /** null: follow the system's "reduce motion" setting. */
  reduceMotion: boolean | null;
  underlineLinks: boolean;
}

const KEY = "lab3l-preferences";
const DEFAULTS: Preferences = { theme: "system", textSize: "default", reduceMotion: null, underlineLinks: false };
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

function load(): Preferences {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
  } catch {
    return DEFAULTS;
  }
}

export function motionReduced(prefs: Preferences = load()) {
  return prefs.reduceMotion ?? motionQuery.matches;
}

function apply(prefs: Preferences) {
  const root = document.documentElement;
  const dark = prefs.theme === "dark" || (prefs.theme === "system" && darkQuery.matches);
  root.classList.toggle("dark", dark);
  root.dataset.text = prefs.textSize;
  root.dataset.motion = motionReduced(prefs) ? "reduce" : "full";
  root.dataset.links = prefs.underlineLinks ? "underline" : "auto";
}

export function usePreferences() {
  const [prefs, setPrefs] = useState(load);

  useEffect(() => {
    apply(prefs);
    const onChange = () => apply(prefs);
    darkQuery.addEventListener("change", onChange);
    motionQuery.addEventListener("change", onChange);
    return () => {
      darkQuery.removeEventListener("change", onChange);
      motionQuery.removeEventListener("change", onChange);
    };
  }, [prefs]);

  const update = (change: Partial<Preferences>) => {
    setPrefs((old) => {
      const next = { ...old, ...change };
      try {
        localStorage.setItem(KEY, JSON.stringify(next));
      } catch {
        // Private browsing: the setting still applies for this visit.
      }
      return next;
    });
  };
  const reset = () => {
    try {
      localStorage.removeItem(KEY);
    } catch {
      // ignore
    }
    setPrefs(DEFAULTS);
  };
  return { prefs, update, reset };
}
