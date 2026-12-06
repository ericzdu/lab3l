# lab3l public site

The public project site, served by GitHub Pages at https://ericzdu.github.io/lab3l/.
Separate from `ui/` (a local research tool) and Studio (the local demo control room).

```sh
cd site
pnpm install
pnpm dev        # http://localhost:5173/lab3l/
pnpm build      # type-check and build to dist/
```

Pushes to `main` that touch `site/` deploy automatically (`.github/workflows/site.yml`);
pull requests only check that it builds.

- Pages: `src/pages/` (hash routes in `src/App.tsx`, so deep links work on Pages).
- Images: `public/img/`. `hero.jpg` and `overview.jpg` are MuJoCo renders of the
  `set_the_table_real` scene (operator and overview cameras from `view_dual_arms.configure_camera`).
- Colors follow Studio (`shadow-hand-teleop/scripts/studio/static/app.css`).
