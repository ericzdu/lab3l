import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import Home from "./pages/Home";
import Gallery from "./pages/Gallery";
import Dataset from "./pages/Dataset";
import Login from "./pages/Login";
import Credits from "./pages/Credits";
import Accessibility from "./pages/Accessibility";
import DisplaySettings from "./components/DisplaySettings";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

// The demo pulls in three.js and MuJoCo (WebAssembly): load it only when opened.
const Demo = lazy(() => import("./pages/Demo"));
const Import = lazy(() => import("./pages/Import"));

// Hash routes (#/gallery) so every page works on GitHub Pages without a
// server-side fallback for deep links. A route may carry a query: #/demo?episode=…
const NAV = [
  { path: "/", label: "Overview", title: "lab3l", component: Home },
  { path: "/demo", label: "Demo", title: "Demo · lab3l", component: Demo },
  { path: "/gallery", label: "Gallery", title: "Gallery · lab3l", component: Gallery },
  { path: "/import", label: "Import", title: "Import · lab3l", component: Import },
  { path: "/dataset", label: "Dataset", title: "Dataset · lab3l", component: Dataset },
] as const;
const OTHER = [
  { path: "/login", title: "Log in · lab3l", component: Login },
  { path: "/credits", title: "Credits · lab3l", component: Credits },
  { path: "/accessibility", title: "Accessibility · lab3l", component: Accessibility },
] as const;
const ROUTES = [...NAV, ...OTHER];

function currentPath() {
  const path = window.location.hash.replace(/^#/, "").split("?")[0] || "/";
  return ROUTES.some((route) => route.path === path) ? path : "/";
}

export default function App() {
  const [path, setPath] = useState(currentPath);
  const mainRef = useRef<HTMLElement>(null);
  const firstRender = useRef(true);

  useEffect(() => {
    const onChange = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const route = ROUTES.find((r) => r.path === path)!;
  const Page = route.component;

  // A page change keeps no focus of its own: move it to the new page's heading,
  // so keyboard and screen-reader users start at the top of what they opened.
  useEffect(() => {
    document.title = route.title;
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    const focusHeading = () => {
      const heading = mainRef.current?.querySelector("h1");
      const target = (heading ?? mainRef.current) as HTMLElement | null;
      target?.setAttribute("tabindex", "-1");
      target?.focus({ preventScroll: true });
    };
    // The demo loads lazily: wait a moment for its heading.
    const timer = window.setTimeout(focusHeading, 50);
    return () => window.clearTimeout(timer);
  }, [route]);

  return (
    <div className="flex min-h-svh flex-col">
      <a
        href="#main"
        onClick={(event) => {
          event.preventDefault();
          mainRef.current?.focus();
        }}
        className="sr-only z-50 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to main content
      </a>
      <header className="sticky top-0 z-20 border-b bg-background/80 backdrop-blur supports-[backdrop-filter]:bg-background/60">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-6 py-3">
          <a href="#/" className="rounded-sm font-mono text-sm font-semibold tracking-tight">
            lab3l<span className="sr-only">, home</span>
          </a>
          <div className="flex flex-wrap items-center gap-1">
            <nav aria-label="Main" className="flex flex-wrap items-center gap-1">
              {NAV.map((page) => (
                <Button
                  key={page.path}
                  asChild
                  variant="ghost"
                  size="sm"
                  className={cn("text-muted-foreground", page.path === path && "bg-accent text-accent-foreground")}
                >
                  <a href={`#${page.path}`} aria-current={page.path === path ? "page" : undefined}>
                    {page.label}
                  </a>
                </Button>
              ))}
              <Button asChild variant="ghost" size="sm" className="text-muted-foreground">
                <a href="https://github.com/ericzdu/lab3l">
                  GitHub <ArrowUpRight aria-hidden="true" />
                  <span className="sr-only">(opens the GitHub repository)</span>
                </a>
              </Button>
            </nav>
            <DisplaySettings />
            <Button asChild variant="outline" size="sm" className="ml-1">
              <a href="#/login" aria-current={path === "/login" ? "page" : undefined}>Log in</a>
            </Button>
          </div>
        </div>
      </header>
      <main id="main" ref={mainRef} tabIndex={-1} className="flex-1 outline-none">
        <Suspense
          fallback={<p role="status" className="mx-auto max-w-6xl px-6 py-14 text-sm text-muted-foreground">Loading…</p>}
        >
          <Page />
        </Suspense>
      </main>
      <footer className="border-t">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-6 py-8 text-xs text-muted-foreground">
          <p className="font-medium text-foreground">lab3l · Holos Team 1</p>
          <nav aria-label="Footer" className="flex gap-4">
            <a className="rounded-sm underline-offset-4 hover:text-foreground hover:underline" href="#/credits">Credits</a>
            <a className="rounded-sm underline-offset-4 hover:text-foreground hover:underline" href="#/accessibility">Accessibility</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
