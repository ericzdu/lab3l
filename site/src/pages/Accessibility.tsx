const FEATURES = [
  ["Keyboard", "Every page works with the keyboard alone. “Skip to main content” is the first stop when you press Tab, and the focused element is always outlined. The demo can be driven entirely from the keyboard."],
  ["Display settings", "The Display menu at the top sets light or dark theme, larger text, reduced motion and underlined links. By default they follow your system settings."],
  ["Screen readers", "Pages use headings, landmarks and labeled controls. Opening a page moves focus to its heading, and loading and status messages are announced."],
  ["Color", "Text meets WCAG AA contrast in both themes. Phases, outcomes and states always carry a text label, never color alone, and every chart has the same numbers as text or in a table."],
  ["Motion", "Replays can be paused, and they start paused when reduced motion is on."],
  ["Zoom", "Pages reflow down to a 320 px wide window, also with the largest text size, without scrolling sideways. Wide data tables scroll on their own."],
];

export default function Accessibility() {
  return (
    <section className="mx-auto max-w-3xl px-6 py-14">
      <h1 className="text-4xl font-semibold tracking-tight">Accessibility</h1>
      <p className="mt-3 text-lg leading-relaxed text-muted-foreground">
        We aim for this site to meet WCAG 2.2 level AA. Every change to it is checked automatically: axe-core
        on every page in light and dark themes, keyboard navigation, reduced motion, and layout at 320 px wide
        with the largest text size.
      </p>
      <dl className="mt-10 divide-y rounded-lg border">
        {FEATURES.map(([name, text]) => (
          <div key={name} className="grid gap-1 p-4 text-sm sm:grid-cols-[10rem_1fr] sm:gap-4">
            <dt className="font-medium">{name}</dt>
            <dd className="text-muted-foreground">{text}</dd>
          </div>
        ))}
      </dl>
      <h2 className="mt-10 mb-2 text-xl font-semibold tracking-tight">Known limits</h2>
      <p className="text-sm leading-relaxed text-muted-foreground">
        The 3D simulation itself is visual. Its state (task progress, the held object and the current phase)
        is shown as text beside it, but the scene cannot be described in full.
      </p>
      <h2 className="mt-10 mb-2 text-xl font-semibold tracking-tight">Report a problem</h2>
      <p className="text-sm leading-relaxed text-muted-foreground">
        If something is hard to use, please{" "}
        <a className="text-foreground underline underline-offset-4" href="https://github.com/ericzdu/lab3l/issues/new">open an issue on GitHub</a>{" "}
        and tell us the page, what you were trying to do, and the browser or assistive technology you use.
      </p>
    </section>
  );
}
