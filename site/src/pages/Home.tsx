const base = import.meta.env.BASE_URL;

const PIPELINE = [
  { title: "Vision Pro", text: "Hand and wrist tracking streamed live from Apple Vision Pro." },
  { title: "Retargeting", text: "Human finger bend, thumb opposition and wrist pose mapped to robot joints." },
  { title: "Simulation", text: "Two Shadow Hands on human-shaped arms act on a tabletop in MuJoCo." },
  { title: "Demonstrations", text: "Every attempt saved as HDF5 with video, phases and a success label." },
];

const BUILT = [
  ["Live teleoperation", "Vision Pro tracking drives both Shadow Hands and arms in real time; keyboard control works without a headset."],
  ["Scored tabletop tasks", "cup_to_tray, apple_to_plate, block_to_plate, block_on_big_block and set_the_table, each checked automatically."],
  ["Labeled recordings", "Robot state, raw tracking input, object poses, contacts and video, labeled with phases and success or failure."],
  ["lab3l Studio", "A browser control room to connect, calibrate, record and review each attempt with its video and phase timeline."],
  ["Headset view", "The rendered simulation streamed back into the Vision Pro, so the operator never looks at the laptop."],
  ["Real 3D objects", "Objects photographed and converted to 3D with SAM 3D, imported with real size, mass and collision shape."],
  ["Randomized layouts", "Seeded variation of object placement, mass and friction between episodes, stored with every recording."],
  ["Episode audit", "Checks recorded episodes and selects the ones fit for training a policy."],
];

const LIMITS = [
  "Shoulders are fixed, which limits how far the arms reach.",
  "Finger spread and thumb rotation are not retargeted yet; grasps can use an optional, clearly flagged grasp assist.",
  "Success and phase labels are heuristics, not yet checked against human labels.",
  "This is simulation driven by human tracking. No policy has been trained on the data yet.",
];

const TEAM = ["Eric Du", "Aadya Ganjigunta", "Helena Huang", "Kyle Ehrenreich", "Nick Tiesi", "Emma Zhang"];

export default function Home() {
  return (
    <>
      <section className="hero">
        <div className="hero-text">
          <p className="eyebrow">Holos Team 1</p>
          <h1>Teleoperating robot hands with Apple Vision Pro</h1>
          <p className="lead">
            lab3l turns a person's hand movements into robot demonstrations. An operator wearing a Vision Pro
            controls two simulated Shadow Hands in real time, and every attempt is recorded as a labeled
            example for training robot manipulation policies.
          </p>
          <div className="actions">
            <a className="primary" href="#/demo">Try it in your browser</a>
            <a className="secondary" href="https://github.com/ericzdu/lab3l">Source on GitHub</a>
          </div>
        </div>
        <figure className="hero-image">
          <img src={`${base}img/hero.jpg`} alt="Two simulated Shadow Hands above a table with an apple, a plate, a block and a tray, seen from the operator's point of view." />
          <figcaption>The operator's view of the set_the_table task in simulation.</figcaption>
        </figure>
      </section>

      <section className="band">
        <h2>How it works</h2>
        <ol className="pipeline">
          {PIPELINE.map((step, i) => (
            <li key={step.title}>
              <span className="step-num">{i + 1}</span>
              <h3>{step.title}</h3>
              <p>{step.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="band split">
        <div>
          <h2>What's built</h2>
          <dl className="built">
            {BUILT.map(([name, text]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{text}</dd>
              </div>
            ))}
          </dl>
        </div>
        <figure className="side-image">
          <img src={`${base}img/overview.jpg`} alt="Overview of the simulated workspace: two human-shaped robot arms with Shadow Hands reaching over a table." />
          <figcaption>Human-shaped arms with Shadow Hands over the tabletop workspace.</figcaption>
        </figure>
      </section>

      <section className="band">
        <h2>Status</h2>
        <p>A working prototype, not a validated controller or a trained policy. Known limits:</p>
        <ul className="limits">
          {LIMITS.map((limit) => (
            <li key={limit}>{limit}</li>
          ))}
        </ul>
      </section>

      <section className="band">
        <h2>Team</h2>
        <ul className="team">
          {TEAM.map((name) => (
            <li key={name}>{name}</li>
          ))}
        </ul>
      </section>
    </>
  );
}
