import { useEffect, useState } from "react";

const media = () => window.matchMedia("(prefers-color-scheme: dark)");

function read() {
  try {
    const t = localStorage.getItem("theme");
    if (t === "light" || t === "dark") return t;
  } catch {}
  return "system";
}

/** Returns [preference, resolved, setPreference]; preference is light | dark | system. */
export function useTheme() {
  const [pref, setPref] = useState(read);
  const [systemDark, setSystemDark] = useState(() => media().matches);

  useEffect(() => {
    const m = media();
    const onChange = (e) => setSystemDark(e.matches);
    m.addEventListener("change", onChange);
    return () => m.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (pref === "system") delete root.dataset.theme;
    else root.dataset.theme = pref;
    try {
      if (pref === "system") localStorage.removeItem("theme");
      else localStorage.setItem("theme", pref);
    } catch {}
  }, [pref]);

  const resolved = pref === "system" ? (systemDark ? "dark" : "light") : pref;
  return [pref, resolved, setPref];
}
