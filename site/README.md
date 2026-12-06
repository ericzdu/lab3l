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

## Browser demo (`#/demo`)

MuJoCo runs in the page (`@mujoco/mujoco`, WebAssembly; keep its version equal to the
Python `mujoco` pin) and three.js draws it. `src/pages/Demo.tsx` is loaded only when opened.

- **Scenes** (`public/sim/<task>/scene.xml` + `meta.json`, meshes in `public/sim/assets/`, gzipped)
  come from the desktop scene builder. Regenerate after changing the scene or objects:
  ```sh
  cd shadow-hand-teleop
  .venv/bin/python scripts/export_web_scene.py            # set_the_table_real, cup_to_tray, sam_apple_to_plate
  ```
- **Replays** (`public/sim/episodes/`) are recorded episodes, converted to per-frame `qpos`:
  ```sh
  .venv/bin/python scripts/export_web_episodes.py data/episodes/<id> [...]
  ```
  The episode's task needs an exported scene. Replay is kinematic (exactly what was recorded).
- **Lighting**: a sunny HDRI (`public/sim/env/`, CC0) lights the scene and is the blurred
  backdrop; the shadow-casting light is placed at the brightest point of the sky.
- **Keyboard mode** (`src/sim/keyboard.ts`) uses the desktop key map. Unlike the desktop, it moves each
  wrist with a weld to its goal body (added by the exporter), so arm posture can differ. Grasp
  assist and a live success check are ports of `grasp_assist.py` and an approximation of the labeler.
