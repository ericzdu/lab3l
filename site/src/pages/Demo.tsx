import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CONTROL_KEYS, KeyboardControl, type KeyboardStatus } from "../sim/keyboard";
import { loadEpisodeFrames, loadEpisodeIndex, loadScene, type LoadedScene } from "../sim/loader";
import { SceneRenderer } from "../sim/renderer";
import { PHASE_COLORS, type EpisodeInfo } from "../sim/types";

const TASKS = [
  { id: "set_the_table_real", label: "Set the table", text: "Apple and block onto the plate" },
  { id: "cup_to_tray", label: "Cup to tray", text: "Move the cup into the tray, upright" },
  { id: "sam_apple_to_plate", label: "SAM 3D apple", text: "The team's photographed apple onto the plate" },
];
const SPEEDS = [0.5, 1, 2];
const KEYS: [string, string][] = [
  ["1 / 2", "Select left / right hand"],
  ["W S", "Forward / back"],
  ["A D", "Left / right"],
  ["R V", "Up / down"],
  ["F / O", "Close / open both hands"],
  ["I K", "Bend wrist up / down"],
  ["J L", "Tilt left / right"],
  ["U P", "Turn palm"],
  ["H", "Reset"],
  ["Space", "Pause"],
];

type Mode = "replay" | "keyboard";

function label(name: string) {
  return name.replaceAll("_", " ");
}

export default function Demo() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SceneRenderer | null>(null);
  const sceneRef = useRef<LoadedScene | null>(null);
  const controlRef = useRef<KeyboardControl | null>(null);
  const framesRef = useRef<Float32Array | null>(null);
  const playRef = useRef({ time: 0, playing: true, speed: 1 });

  const [task, setTask] = useState(TASKS[0].id);
  const [mode, setMode] = useState<Mode>("replay");
  const [loading, setLoading] = useState<string | null>("Loading MuJoCo…");
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = useState<EpisodeInfo[]>([]);
  const [episodeId, setEpisodeId] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [status, setStatus] = useState<KeyboardStatus | null>(null);
  const [focused, setFocused] = useState(false);
  const [sceneVersion, setSceneVersion] = useState(0);
  const touchOnly = useMemo(() => window.matchMedia("(pointer: coarse)").matches, []);

  // Dev server only: lets a test script read the live simulation.
  if (import.meta.env.DEV) Object.assign(window, { __demo: { sceneRef, controlRef, rendererRef } });

  const episodes = index.filter((e) => e.task === task);
  const episode = episodes.find((e) => e.id === episodeId) ?? null;

  // Renderer: once.
  useEffect(() => {
    try {
      rendererRef.current = new SceneRenderer(canvasRef.current!);
    } catch {
      setError("This browser can't show 3D graphics (WebGL is unavailable).");
    }
    loadEpisodeIndex().then(setIndex).catch(() => setIndex([]));
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, []);

  // Scene: per task.
  useEffect(() => {
    if (!rendererRef.current) return;
    if (typeof WebAssembly === "undefined") {
      setError("This browser can't run the simulation (WebAssembly is unavailable).");
      return;
    }
    let cancelled = false;
    setLoading("Loading the scene…");
    controlRef.current = null;
    loadScene(task, (done, total) => !cancelled && setLoading(`Loading the scene… ${done} / ${total} files`))
      .then((scene) => {
        if (cancelled) {
          scene.data.delete();
          scene.model.delete();
          return;
        }
        const old = sceneRef.current;
        sceneRef.current = scene;
        old?.data.delete();
        old?.model.delete();
        scene.data.qpos.set(scene.meta.home_qpos);
        scene.mj.mj_forward(scene.model, scene.data);
        rendererRef.current!.build(scene.model);
        rendererRef.current!.setView(scene.meta.cameras.operator);
        setLoading(null);
        setSceneVersion((v) => v + 1);
      })
      .catch((e: unknown) => !cancelled && setError(`The simulation failed to load: ${e instanceof Error ? e.message : e}`));
    return () => {
      cancelled = true;
    };
  }, [task]);

  // Pick the first episode of the task.
  useEffect(() => {
    setEpisodeId(episodes[0]?.id ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task, index]);

  // Replay frames for the chosen episode.
  useEffect(() => {
    framesRef.current = null;
    playRef.current.time = 0;
    setTime(0);
    if (!episode) return;
    let cancelled = false;
    loadEpisodeFrames(episode)
      .then((frames) => {
        if (!cancelled) framesRef.current = frames;
      })
      .catch((e: unknown) => setError(`The episode failed to load: ${e instanceof Error ? e.message : e}`));
    return () => {
      cancelled = true;
    };
  }, [episode]);

  // Keyboard control: whenever that mode is on for a loaded scene.
  useEffect(() => {
    const scene = sceneRef.current;
    if (mode !== "keyboard" || !scene) {
      controlRef.current = null;
      setStatus(null);
      return;
    }
    controlRef.current = new KeyboardControl(scene.mj, scene.model, scene.data, scene.meta);
    setStatus(controlRef.current.status());
  }, [mode, sceneVersion]);

  // One loop for physics/replay and drawing.
  useEffect(() => {
    let frame = 0;
    let last = performance.now();
    let lastUi = 0;
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      const scene = sceneRef.current, renderer = rendererRef.current;
      if (!scene || !renderer) return;
      const control = controlRef.current;
      if (mode === "keyboard" && control) {
        control.advance(dt);
        if (now - lastUi > 200) {
          setStatus(control.status());
          lastUi = now;
        }
      } else if (mode === "replay") {
        const frames = framesRef.current;
        if (frames && episode) {
          const play = playRef.current;
          if (play.playing) play.time = (play.time + dt * play.speed) % episode.duration;
          const k = Math.min(episode.frames - 1, Math.floor(play.time * episode.fps));
          scene.data.qpos.set(frames.subarray(k * episode.nq, (k + 1) * episode.nq));
          scene.mj.mj_kinematics(scene.model, scene.data);
          if (now - lastUi > 100) {
            setTime(play.time);
            lastUi = now;
          }
        }
      }
      renderer.render(scene.data);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [mode, episode]);

  const onKeyDown = useCallback((event: React.KeyboardEvent) => {
    const key = event.key.toLowerCase();
    if (mode !== "keyboard" || !controlRef.current || !CONTROL_KEYS.has(key)) return;
    event.preventDefault();
    controlRef.current.key(key);
    setStatus(controlRef.current.status());
  }, [mode]);

  const togglePlay = () => {
    playRef.current.playing = !playRef.current.playing;
    setPlaying(playRef.current.playing);
  };
  const seek = (value: number) => {
    playRef.current.time = value;
    setTime(value);
  };
  const changeSpeed = (value: number) => {
    playRef.current.speed = value;
    setSpeed(value);
  };
  const view = (name: "operator" | "overview") => {
    const scene = sceneRef.current;
    if (scene) rendererRef.current?.setView(scene.meta.cameras[name]);
  };

  const phase = episode?.segments.find((s) => time >= s.start && time < s.end);

  return (
    <section className="band demo">
      <p className="eyebrow">Live in your browser</p>
      <h1>Try the simulation</h1>
      <p className="lead">
        The same MuJoCo scene the Vision Pro operator uses, running in this page with MuJoCo's WebAssembly build.
        Watch a recorded demonstration, or take the controls yourself.
      </p>

      <div className="demo-bar">
        <div className="segmented" role="tablist" aria-label="Task">
          {TASKS.map((t) => (
            <button key={t.id} role="tab" aria-selected={task === t.id} className={task === t.id ? "on" : ""}
              onClick={() => setTask(t.id)} title={t.text} disabled={!!loading && !error}>
              {t.label}
            </button>
          ))}
        </div>
        <div className="segmented" role="tablist" aria-label="Mode">
          <button role="tab" aria-selected={mode === "replay"} className={mode === "replay" ? "on" : ""}
            onClick={() => setMode("replay")}>Watch a replay</button>
          <button role="tab" aria-selected={mode === "keyboard"} className={mode === "keyboard" ? "on" : ""}
            onClick={() => setMode("keyboard")} disabled={touchOnly}
            title={touchOnly ? "Needs a keyboard" : undefined}>Drive it yourself</button>
        </div>
      </div>
      <p className="muted task-text">{TASKS.find((t) => t.id === task)!.text}.</p>

      <div className="demo-layout">
        <div className="demo-main">
          <div className={`stage${mode === "keyboard" ? " interactive" : ""}`} onKeyDown={onKeyDown}>
            <canvas ref={canvasRef} tabIndex={0} aria-label="Simulation view"
              onFocus={() => setFocused(true)} onBlur={() => setFocused(false)} />
            {(loading || error) && (
              <div className={`overlay${error ? " error" : ""}`}>{error ?? loading}</div>
            )}
            {!loading && !error && mode === "keyboard" && !focused && (
              <button className="overlay hint" onClick={() => canvasRef.current?.focus()}>
                Click here, then use the keys listed on the right
              </button>
            )}
            <div className="views">
              <button onClick={() => view("operator")}>Operator view</button>
              <button onClick={() => view("overview")}>Overview</button>
            </div>
            {mode === "keyboard" && status?.paused && <div className="paused">Paused</div>}
          </div>

          {mode === "replay" && episode && (
            <>
              <div className="player">
                <button className="play" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
                  {playing ? "❚❚" : "▶"}
                </button>
                <input type="range" min={0} max={episode.duration} step={0.01} value={time}
                  onChange={(e) => seek(Number(e.target.value))} aria-label="Time" />
                <span className="clock">{time.toFixed(1)} / {episode.duration.toFixed(1)} s</span>
                <select value={speed} onChange={(e) => changeSpeed(Number(e.target.value))} aria-label="Speed">
                  {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
                </select>
              </div>
              <div className="timeline" aria-label="Phases">
                {episode.segments.map((s, i) => (
                  <div key={i} className="seg" title={`${s.phase}${s.object ? ` · ${label(s.object)}` : ""}`}
                    style={{
                      left: `${(s.start / episode.duration) * 100}%`,
                      width: `${((s.end - s.start) / episode.duration) * 100}%`,
                      background: PHASE_COLORS[s.phase] ?? "#5f737a",
                    }}>
                    <span>{s.phase}</span>
                  </div>
                ))}
                <div className="cursor" style={{ left: `${(time / episode.duration) * 100}%` }} />
              </div>
            </>
          )}
        </div>

        <aside className="demo-side">
          {mode === "replay" && (
            episodes.length === 0 ? (
              <p className="muted">No replays for this task yet.</p>
            ) : (
              <>
                <h3>Replay</h3>
                {episode && (
                  <p>
                    <span className={`badge ${episode.outcome === "success" ? "success" : "fail"}`}>
                      {episode.outcome === "success" ? "SUCCESS" : `FAILED${episode.failure_reason ? `: ${label(episode.failure_reason)}` : ""}`}
                    </span>
                  </p>
                )}
                <dl className="facts">
                  <div><dt>Phase</dt><dd>
                    <span className="swatch" style={{ background: PHASE_COLORS[phase?.phase ?? ""] ?? "transparent" }} />
                    {phase?.phase ?? "–"}{phase?.object ? ` (${label(phase.object)})` : ""}
                  </dd></div>
                  {episode && <div><dt>Source</dt><dd>
                    {episode.source === "scripted_demo" ? "Scripted demonstration" : "Recorded teleoperation"}
                  </dd></div>}
                  {episode && <div><dt>Grasp assist</dt><dd>{episode.grasp_assist ? "On" : "Off"}</dd></div>}
                  {episode && <div><dt>Length</dt><dd>{episode.duration.toFixed(1)} s</dd></div>}
                </dl>
                {episodes.length > 1 && (
                  <select value={episodeId ?? ""} onChange={(e) => setEpisodeId(e.target.value)} aria-label="Episode">
                    {episodes.map((e) => <option key={e.id} value={e.id}>{e.id}</option>)}
                  </select>
                )}
                <p className="muted small">
                  Phases and the outcome were labeled automatically from the recording. Scripted demonstrations
                  are generated by code; recordings of people teleoperating will be added here.
                </p>
              </>
            )
          )}

          {mode === "keyboard" && (
            <>
              <h3>Status</h3>
              {status && (
                <>
                  <p>Controlling the <strong>{status.selected}</strong> hand
                    {status.holding.left || status.holding.right
                      ? ` · holding ${label((status.holding.left ?? status.holding.right)!)}`
                      : ""}</p>
                  <ul className="checks">
                    {status.steps.map((s) => (
                      <li key={s.name} className={s.onTarget ? "ok" : ""}>
                        {s.onTarget ? "✓" : "○"} {label(s.object)} on target
                      </li>
                    ))}
                  </ul>
                  {status.complete && <p className="badge success">TASK COMPLETE</p>}
                </>
              )}
              <button className="secondary" onClick={() => {
                controlRef.current?.reset();
                canvasRef.current?.focus();
              }}>Reset</button>

              <h3 className="keys-head">Keys</h3>
              <dl className="keys">
                {KEYS.map(([k, text]) => (
                  <div key={k}><dt><kbd>{k}</kbd></dt><dd>{text}</dd></div>
                ))}
              </dl>
              <p className="muted small">
                Grasp assist is on: a closed hand touching an object holds it, as in the live demo. This browser
                version moves each wrist directly, so the arm pose can differ from the desktop simulator, and
                the check here is a live approximation of the recording labeler.
              </p>
            </>
          )}
        </aside>
      </div>
    </section>
  );
}
