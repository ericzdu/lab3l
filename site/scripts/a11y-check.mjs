// Accessibility check for the built site (run `pnpm build` first, then `pnpm a11y`).
//
// - axe-core (WCAG 2.0/2.1/2.2 A and AA rules) on every page, in light and dark
//   themes, plus the states that only appear after interaction: an opened episode,
//   the display settings, the login form with errors, the demo's webcam mode.
// - Keyboard: "Skip to main content" is the first Tab stop and works; changing
//   page moves focus to the new page's heading.
// - Reflow: no sideways scrolling at 320 px wide with the largest text size.
// - Reduced motion: the demo replay starts paused.
//
// Uses Playwright's Chromium; set A11Y_CHROME_CHANNEL=chrome to use an installed
// Google Chrome instead (no browser download needed).
import { preview } from "vite";
import { chromium } from "playwright";
import { AxeBuilder } from "@axe-core/playwright";

const PAGES = ["/", "/demo", "/gallery", "/dataset", "/login", "/credits", "/accessibility"];
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];
const failures = [];
let checks = 0;

function fail(where, message) {
  failures.push(`${where}: ${message}`);
}

const server = await preview({ preview: { port: 4319, strictPort: true }, logLevel: "error" });
const base = "http://localhost:4319/lab3l/";
const browser = await chromium.launch({
  channel: process.env.A11Y_CHROME_CHANNEL || undefined,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});

async function open(path, { prefs = {}, width = 1280, height = 900 } = {}) {
  const context = await browser.newContext({ viewport: { width, height } });
  await context.addInitScript((p) => localStorage.setItem("lab3l-preferences", JSON.stringify(p)), prefs);
  const page = await context.newPage();
  await page.goto(`${base}#${path}`);
  await settle(page, path);
  return page;
}

async function settle(page, path) {
  await page.waitForLoadState("networkidle");
  if (path.startsWith("/dataset")) await page.getByRole("heading", { name: "Episodes" }).waitFor();
  if (path.startsWith("/demo")) {
    // The scene loads for a while; wait until the loading message is gone (or failed).
    await page.waitForFunction(() => !document.querySelector('[role="status"] .animate-spin'), null, { timeout: 60000 })
      .catch(() => {});
  }
}

async function axe(page, where) {
  checks += 1;
  const result = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  for (const v of result.violations) {
    const targets = v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ");
    fail(where, `[${v.impact}] ${v.id}: ${v.help} (${v.nodes.length}×: ${targets})`);
  }
}

try {
  // 1. axe on every page, both themes.
  for (const theme of ["light", "dark"]) {
    for (const path of PAGES) {
      const page = await open(path, { prefs: { theme } });
      await axe(page, `${path} (${theme})`);

      if (path === "/dataset") {
        await page.getByRole("button", { name: "Open all" }).click();
        await axe(page, `${path} episodes opened (${theme})`);
        await page.getByRole("button", { name: "Play replay" }).first().click();
        await page.getByRole("slider", { name: "Replay position" }).waitFor();
        await page.waitForFunction(() => !document.querySelector('[role="status"] .animate-spin'), null, { timeout: 60000 })
          .catch(() => {});
        await axe(page, `${path} replay open (${theme})`);
      }
      if (path === "/demo") {
        await page.getByRole("radio", { name: "Use your webcam" }).click();
        await page.getByRole("button", { name: "Start camera" }).waitFor();
        await page.waitForTimeout(400); // let the selected toggle's color transition finish
        await axe(page, `${path} webcam mode (${theme})`);
      }
      if (path === "/login") {
        await page.getByRole("button", { name: "Log in", exact: true }).last().click();
        await axe(page, `${path} with errors (${theme})`);
        checks += 1;
        const focused = await page.evaluate(() => document.activeElement?.getAttribute("type"));
        if (focused !== "email") fail(`${path}`, "after a failed submit, focus is not on the first invalid field");
      }
      if (path === "/") {
        await page.getByRole("button", { name: "Display" }).click();
        await page.getByRole("dialog").waitFor();
        await page.waitForTimeout(400); // let the opening fade finish
        await axe(page, `display settings (${theme})`);
      }
      await page.context().close();
    }
  }

  // 2. Keyboard: skip link, and focus after a page change.
  {
    const page = await open("/");
    checks += 1;
    await page.keyboard.press("Tab");
    const first = await page.evaluate(() => document.activeElement?.textContent?.trim());
    if (first !== "Skip to main content") fail("keyboard", `first Tab stop is "${first}", not the skip link`);
    await page.keyboard.press("Enter");
    const afterSkip = await page.evaluate(() => document.activeElement?.id);
    if (afterSkip !== "main") fail("keyboard", "the skip link does not move focus to the main content");

    checks += 1;
    await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Dataset" }).click();
    await page.getByRole("heading", { level: 1, name: "Dataset" }).waitFor();
    await page.waitForTimeout(200);
    const focus = await page.evaluate(() => document.activeElement?.tagName);
    if (focus !== "H1") fail("keyboard", `after opening a page, focus is on ${focus}, not its heading`);
    checks += 1;
    if ((await page.title()) !== "Dataset · lab3l") fail("titles", `Dataset page title is "${await page.title()}"`);
    await page.context().close();
  }

  // 3. Reflow at 320 px with the largest text.
  for (const path of PAGES) {
    checks += 1;
    const page = await open(path, { prefs: { textSize: "larger" }, width: 320, height: 640 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    if (overflow > 1) fail(`${path} at 320 px, larger text`, `page scrolls sideways by ${overflow} px`);
    await page.context().close();
  }

  // 4. Reduced motion: the replay waits for the play button.
  {
    checks += 1;
    const page = await open("/demo", { prefs: { reduceMotion: true } });
    const play = page.getByRole("button", { name: /^(Play|Pause)$/ });
    if (await play.count()) {
      const label = await play.getAttribute("aria-label");
      if (label !== "Play") fail("reduced motion", "the demo replay starts playing");
    } else {
      fail("reduced motion", "no replay controls were found on the demo page");
    }
    await page.context().close();
  }
} finally {
  await browser.close();
  await new Promise((resolve) => server.httpServer.close(resolve));
}

if (failures.length) {
  console.error(`Accessibility check: ${failures.length} problem(s) in ${checks} checks\n`);
  for (const f of failures) console.error(`  ✗ ${f}`);
  process.exit(1);
}
console.log(`Accessibility check: all ${checks} checks passed.`);
