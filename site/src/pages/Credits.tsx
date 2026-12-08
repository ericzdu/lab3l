// Third-party work used on this site, with the credit each license asks for.
// Keep in step with public/sim/licenses/README.md.
const REPO = "https://github.com/ericzdu/lab3l/blob/main";

const MODELS = [
  {
    name: "Apple, plate and block models",
    source: <>From the <a href="https://www.ycbbenchmarks.com">YCB Object and Model Set</a> (Calli et al., 2015).</>,
    license: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>,
    changes: <>Converted, rescaled and given collision shapes; see the <a href={`${REPO}/shadow-hand-teleop/assets/objects/ATTRIBUTION.md`}>attribution notes</a>.</>,
  },
  {
    name: "Shadow Hand models",
    source: <>From <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand">MuJoCo Menagerie</a> by Google DeepMind.</>,
    license: <a href={`${import.meta.env.BASE_URL}sim/licenses/shadow_hand-Apache-2.0.txt`}>Apache License 2.0</a>,
    changes: "Unmodified mesh files, compressed.",
  },
  {
    name: "Sky",
    source: <>“Kloofendal 48d Partly Cloudy (Pure Sky)” by Greg Zaal and Jarod Guest, <a href="https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky">Poly Haven</a>.</>,
    license: <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0</a>,
    changes: null,
  },
  {
    name: "Cup, tray, table, SAM 3D apple and banana",
    source: "Made by the lab3l team.",
    license: null,
    changes: null,
  },
];

const SOFTWARE = [
  ["MuJoCo", "https://mujoco.org", "Apache License 2.0"],
  ["MediaPipe Hand Landmarker", "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker", "Apache License 2.0"],
  ["three.js", "https://threejs.org", "MIT License"],
  ["React", "https://react.dev", "MIT License"],
  ["shadcn/ui", "https://ui.shadcn.com", "MIT License"],
  ["Radix UI", "https://www.radix-ui.com", "MIT License"],
  ["Lucide icons", "https://lucide.dev", "ISC License"],
  ["Tailwind CSS", "https://tailwindcss.com", "MIT License"],
  ["Public Sans", "https://public-sans.digital.gov", "SIL Open Font License 1.1"],
  ["JetBrains Mono", "https://www.jetbrains.com/lp/mono/", "SIL Open Font License 1.1"],
];

export default function Credits() {
  return (
    <section className="mx-auto max-w-3xl px-6 py-14 [&_a]:underline [&_a]:underline-offset-4">
      <h1 className="text-4xl font-semibold tracking-tight">Credits</h1>
      <p className="mt-3 text-lg text-muted-foreground">The models and software this site is built with.</p>

      <h2 className="mt-10 mb-4 text-xl font-semibold tracking-tight">3D models and images</h2>
      <ul className="divide-y rounded-lg border">
        {MODELS.map((m) => (
          <li key={m.name} className="space-y-1 p-4 text-sm">
            <h3 className="font-medium">{m.name}</h3>
            <p className="text-muted-foreground">{m.source}</p>
            {m.license && <p className="text-muted-foreground">License: {m.license}</p>}
            {m.changes && <p className="text-muted-foreground">Changes: {m.changes}</p>}
          </li>
        ))}
      </ul>

      <h2 className="mt-10 mb-4 text-xl font-semibold tracking-tight">Software and fonts</h2>
      <ul className="divide-y rounded-lg border text-sm">
        {SOFTWARE.map(([name, url, license]) => (
          <li key={name} className="flex flex-wrap justify-between gap-2 px-4 py-2.5">
            <a href={url}>{name}</a>
            <span className="text-muted-foreground">{license}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
