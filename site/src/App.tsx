import { useEffect, useState } from "react";
import Home from "./pages/Home";
import Gallery from "./pages/Gallery";
import Dataset from "./pages/Dataset";

// Hash routes (#/gallery) so every page works on GitHub Pages without a
// server-side fallback for deep links.
const PAGES = [
  { path: "/", label: "Overview", component: Home },
  { path: "/gallery", label: "Gallery", component: Gallery },
  { path: "/dataset", label: "Dataset", component: Dataset },
] as const;

function currentPath() {
  const path = window.location.hash.replace(/^#/, "") || "/";
  return PAGES.some((page) => page.path === path) ? path : "/";
}

export default function App() {
  const [path, setPath] = useState(currentPath);

  useEffect(() => {
    const onChange = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const Page = PAGES.find((page) => page.path === path)!.component;

  return (
    <>
      <header className="topbar">
        <a className="brand" href="#/">
          <span className="logo">L3</span>
          <span className="brand-name">lab3l</span>
        </a>
        <nav className="nav">
          {PAGES.map((page) => (
            <a
              key={page.path}
              href={`#${page.path}`}
              className={page.path === path ? "nav-item current" : "nav-item"}
              aria-current={page.path === path ? "page" : undefined}
            >
              {page.label}
            </a>
          ))}
          <a className="nav-item" href="https://github.com/ericzdu/lab3l">
            GitHub
          </a>
        </nav>
      </header>
      <main>
        <Page />
      </main>
      <footer className="footer">
        <p>lab3l · Holos Team 1</p>
        <p className="muted">
          Placeholder object models (apple, plate, block) are derived from the{" "}
          <a href="https://www.ycbbenchmarks.com">YCB Object and Model Set</a> (Calli et al., 2015),{" "}
          licensed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; they were
          converted, rescaled and given collision shapes. Robot hand models from{" "}
          <a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a>.
        </p>
      </footer>
    </>
  );
}
