import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CONTROL_KEYS, KeyboardControl, type KeyboardStatus } from "../sim/keyboard";
import { loadEpisodeFrames, loadEpisodeIndex, loadScene, type LoadedScene } from "../sim/loader";
import { SceneRenderer } from "../sim/renderer";
import { PHASE_COLORS, phaseInk, SIDES, type EpisodeInfo } from "../sim/types";
import { WebcamControl, type WebcamStatus } from "../sim/webcam";
import type * as Tracking from "../sim/handTracker";
import { Camera, CameraOff, Circle, CircleCheck, CircleX, Crosshair, Keyboard, LoaderCircle, MousePointerClick, Pause, Play, RotateCcw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Kbd } from "@/components/ui/kbd";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { motionReduced } from "@/lib/preferences";
import { cn } from "@/lib/utils";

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

const WEBCAM_KEYS: [string, string][] = [
  ["H", "Reset"],
  ["Space", "Pause"],
];

type Mode = "replay" | "keyboard" | "webcam";
type CameraState = "off" | "starting" | "on";

// Segmented control look (shadcn tabs) for single-choice toggle groups.
const SEGMENTED = "h-auto max-w-full flex-wrap gap-0 rounded-lg bg-muted p-[3px]";
const SEGMENT = "h-[30px] rounded-md border border-transparent px-3 text-sm text-muted-foreground hover:bg-transparent hover:text-foreground data-[state=on]:bg-background data-[state=on]:text-foreground data-[state=on]:shadow-sm dark:data-[state=on]:border-input dark:data-[state=on]:bg-input/30";

function label(name: string) {
  return name.replaceAll("_", " ");
}

export default function Demo() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SceneRenderer | null>(null);
  const sceneRef = useRef<LoadedScene | null>(null);
  const controlRef = useRef<KeyboardControl | null>(null);
  const framesRef = useRef<Float32Array | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const trackingRef = useRef<typeof Tracking | null>(null);
  const trackerRef = useRef<Tracking.HandTracker | null>(null);
  const webcamRef = useRef<WebcamControl | null>(null);
  // Reduced motion: replays wait for the play button instead of starting on their own.
  const startPlaying = useMemo(() => !motionReduced(), []);
  const playRef = useRef({ time: 0, playing: startPlaying, speed: 1 });
  // #/demo?episode=<id> opens that episode (links from the Dataset page).
  const wantedRef = useRef(new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("episode"));

  const [task, setTask] = useState(TASKS[0].id);
  const [mode, setMode] = useState<Mode>("replay");
  const [loading, setLoading] = useState<string | null>("Loading MuJoCo…");
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = useState<EpisodeInfo[]>([]);
  const [episodeId, setEpisodeId] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(startPlaying);
  const [speed, setSpeed] = useState(1);
  const [status, setStatus] = useState<KeyboardStatus | null>(null);
  const [focused, setFocused] = useState(false);
  const [sceneVersion, setSceneVersion] = useState(0);
  const touchOnly = useMemo(() => window.matchMedia("(pointer: coarse)").matches, []);
  const webcamAvailable = useMemo(() => !!navigator.mediaDevices?.getUserMedia, []);
  const [camera, setCamera] = useState<CameraState>("off");
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [webcamStatus, setWebcamStatus] = useState<WebcamStatus | null>(null);
  const [videoAspect, setVideoAspect] = useState(4 / 3);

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
    const wanted = index.find((e) => e.id === wantedRef.current);
    if (wanted) {
      if (wanted.task !== task) {
        setTask(wanted.task);
        return;
      }
      wantedRef.current = null;
      setEpisodeId(wanted.id);
      return;
    }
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

  // Live control (keys or webcam): whenever one of those modes is on for a loaded scene.
  useEffect(() => {
    const scene = sceneRef.current;
    if (mode === "replay" || !scene) {
      controlRef.current = null;
      webcamRef.current = null;
      setStatus(null);
      return;
    }
    controlRef.current = new KeyboardControl(scene.mj, scene.model, scene.data, scene.meta);
    webcamRef.current = mode === "webcam" ? new WebcamControl(controlRef.current) : null;
    setStatus(controlRef.current.status());
  }, [mode, sceneVersion]);

  const stopCamera = useCallback(() => {
    trackerRef.current?.stop();
    trackerRef.current = null;
    setCamera("off");
    setWebcamStatus(null);
    const overlay = overlayRef.current;
    overlay?.getContext("2d")?.clearRect(0, 0, overlay.width, overlay.height);
  }, []);

  const startCamera = async () => {
    if (camera !== "off" || !videoRef.current) return;
    setCamera("starting");
    setCameraError(null);
    try {
      trackingRef.current ??= await import("../sim/handTracker");
      const tracker = await trackingRef.current.HandTracker.start(videoRef.current);
      // The mode may have changed while the camera was starting.
      if (!videoRef.current) {
        tracker.stop();
        return;
      }
      trackerRef.current = tracker;
      const video = videoRef.current;
      if (video.videoWidth && video.videoHeight) setVideoAspect(video.videoWidth / video.videoHeight);
      webcamRef.current?.recenter();
      setCamera("on");
    } catch (e) {
      setCameraError(e instanceof Error ? e.message : String(e));
      setCamera("off");
    }
  };

  // The camera is only on in webcam mode, and always off when leaving the page.
  useEffect(() => {
    if (mode !== "webcam") stopCamera();
  }, [mode, stopCamera]);
  useEffect(() => stopCamera, [stopCamera]);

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
      if (mode === "webcam" && control) {
        const webcam = webcamRef.current, tracker = trackerRef.current;
        const tracked = tracker?.detect(now) ?? null;
        if (tracked && overlayRef.current) trackingRef.current?.drawHands(overlayRef.current, tracked);
        webcam?.update(tracked, now);
        control.advance(dt);
        if (now - lastUi > 200) {
          setStatus(control.status());
          setWebcamStatus(tracker && webcam ? webcam.status(now) : null);
          lastUi = now;
        }
      } else if (mode === "keyboard" && control) {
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
    if (mode === "replay" || !controlRef.current || !CONTROL_KEYS.has(key)) return;
    if (mode === "webcam" && key !== "h" && key !== " ") return;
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

  const busy = !!loading && !error;

  return (
    <section className="mx-auto max-w-6xl px-6 pt-5 pb-6">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Try the simulation</h1>
        <p className="text-sm text-muted-foreground">
          The real MuJoCo scene, running in your browser. Watch a recorded demonstration or take the controls.
        </p>
      </div>

      <div className="my-3 flex flex-wrap items-center gap-x-4 gap-y-2.5">
        <ToggleGroup type="single" value={task} onValueChange={(value) => value && setTask(value)}
          aria-label="Task" className={SEGMENTED}>
          {TASKS.map((t) => (
            <ToggleGroupItem key={t.id} value={t.id} title={t.text} disabled={busy} className={SEGMENT}>
              {t.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <ToggleGroup type="single" value={mode} onValueChange={(value) => value && setMode(value as Mode)}
          aria-label="Mode" className={SEGMENTED}>
          <ToggleGroupItem value="replay" className={SEGMENT}><Play aria-hidden="true" />Watch a replay</ToggleGroupItem>
          <ToggleGroupItem value="keyboard" disabled={touchOnly} title={touchOnly ? "Needs a keyboard" : undefined} className={SEGMENT}>
            <Keyboard aria-hidden="true" />Drive it yourself
          </ToggleGroupItem>
          <ToggleGroupItem value="webcam" disabled={!webcamAvailable} title={webcamAvailable ? undefined : "Needs a browser that can use a webcam"} className={SEGMENT}>
            <Camera aria-hidden="true" />Use your webcam
          </ToggleGroupItem>
        </ToggleGroup>
        <p className="text-sm text-muted-foreground">{TASKS.find((t) => t.id === task)!.text}.</p>
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)] items-start gap-6 min-[1000px]:grid-cols-[minmax(0,1fr)_19rem]">
        <div>
          <div
            className={cn(
              "relative overflow-hidden rounded-xl border bg-muted shadow-sm",
              mode !== "replay" && "has-[canvas:focus]:ring-2 has-[canvas:focus]:ring-ring",
            )}
            onKeyDown={onKeyDown}
          >
            <canvas ref={canvasRef} tabIndex={0} aria-label={mode === "keyboard" ? "Simulation view. Use the keys listed under Keys to move the hands."
              : mode === "webcam" ? "Simulation view, driven by your hands on the webcam." : "Simulation view"} className="sim-canvas block w-full outline-none"
              onFocus={() => setFocused(true)} onBlur={() => setFocused(false)} />
            {(loading || error) && (
              <div role={error ? "alert" : "status"} className={cn(
                "absolute inset-0 grid place-items-center bg-background/70 p-5 text-center text-sm backdrop-blur-sm",
                error ? "text-destructive" : "text-muted-foreground",
              )}>
                <span className="inline-flex items-center gap-2">
                  {!error && <LoaderCircle className="size-4 animate-spin" aria-hidden="true" />}
                  {error ?? loading}
                </span>
              </div>
            )}
            {!loading && !error && mode === "keyboard" && !focused && (
              <button
                className="absolute inset-0 grid cursor-pointer place-items-center bg-background/40 p-5 text-sm font-medium backdrop-blur-[2px]"
                onClick={() => canvasRef.current?.focus()}
              >
                <span className="inline-flex items-center gap-2 rounded-md border bg-background px-4 py-2 shadow-sm">
                  <MousePointerClick className="size-4" aria-hidden="true" />
                  Click here, then use the keys listed on the right
                </span>
              </button>
            )}
            <div className="absolute top-2.5 right-2.5 flex gap-1.5">
              <Button size="xs" variant="secondary" className="border bg-background/80 backdrop-blur" onClick={() => view("operator")}>
                Operator view
              </Button>
              <Button size="xs" variant="secondary" className="border bg-background/80 backdrop-blur" onClick={() => view("overview")}>
                Overview
              </Button>
            </div>
            {mode === "webcam" && (
              <div
                className={cn("absolute bottom-2.5 left-2.5 w-32 overflow-hidden rounded-md border bg-black shadow-sm sm:w-44", camera !== "on" && "hidden")}
                style={{ aspectRatio: videoAspect }}
              >
                {/* Mirrored, so it reads like a mirror; tracking reads the unmirrored frames. */}
                <video ref={videoRef} aria-label="Your webcam, mirrored" className="absolute inset-0 size-full -scale-x-100 object-fill" muted playsInline />
                <canvas ref={overlayRef} width={320} height={Math.round(320 / videoAspect)} aria-hidden="true" className="absolute inset-0 size-full" />
              </div>
            )}
            {mode !== "replay" && status?.paused && (
              <Badge variant="secondary" className="absolute top-2.5 left-2.5 border bg-background/80">
                <Pause aria-hidden="true" />Paused
              </Badge>
            )}
          </div>

          {mode === "replay" && episode && (
            <>
              <div className="mt-3 flex flex-wrap items-center gap-3">
                <Button size="icon" className="rounded-full" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
                  {playing ? <Pause className="fill-current" aria-hidden="true" /> : <Play className="fill-current" aria-hidden="true" />}
                </Button>
                <Slider className="min-w-32 flex-1" min={0} max={episode.duration} step={0.01} value={[time]}
                  onValueChange={([value]) => seek(value)} thumbLabel="Replay position"
                  valueText={`${time.toFixed(1)} of ${episode.duration.toFixed(1)} seconds`} />
                <span aria-hidden="true" className="text-right font-mono sm:min-w-32 text-xs text-muted-foreground tabular-nums">
                  {time.toFixed(1)} / {episode.duration.toFixed(1)} s
                </span>
                <Select value={String(speed)} onValueChange={(value) => changeSpeed(Number(value))}>
                  <SelectTrigger size="sm" aria-label="Speed" className="w-20">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {SPEEDS.map((s) => <SelectItem key={s} value={String(s)}>{s}×</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>
              <div className="relative mt-2.5 h-7 overflow-hidden rounded-md bg-muted" aria-hidden="true">
                {episode.segments.map((s, i) => (
                  <div key={i} className="absolute inset-y-0.5 overflow-hidden rounded-sm"
                    title={`${s.phase}${s.object ? ` · ${label(s.object)}` : ""}`}
                    style={{
                      left: `${(s.start / episode.duration) * 100}%`,
                      width: `${((s.end - s.start) / episode.duration) * 100}%`,
                      background: PHASE_COLORS[s.phase] ?? "#5f737a",
                    }}>
                    <span className="px-1.5 font-mono text-[10px] leading-6 font-semibold whitespace-nowrap" style={{ color: phaseInk(s.phase) }}>{s.phase}</span>
                  </div>
                ))}
                <div className="absolute inset-y-0 w-0.5 bg-foreground" style={{ left: `${(time / episode.duration) * 100}%` }} />
              </div>
            </>
          )}
        </div>

        <Card className="gap-4 py-5 text-sm min-[1000px]:sticky min-[1000px]:top-20">
          <CardContent className="space-y-4 px-5">
            {mode === "replay" && (
              episodes.length === 0 ? (
                <p className="text-muted-foreground">No replays for this task yet.</p>
              ) : (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-semibold">Replay</h3>
                    {episode && (episode.outcome === "success" ? (
                      <Badge className="bg-success/15 text-success"><CircleCheck aria-hidden="true" />Success</Badge>
                    ) : (
                      <Badge variant="destructive" className="max-w-48 truncate">
                        <CircleX aria-hidden="true" />Failed{episode.failure_reason ? `: ${label(episode.failure_reason)}` : ""}
                      </Badge>
                    ))}
                  </div>
                  <dl className="space-y-1.5">
                    <Fact name="Phase">
                      <span aria-hidden="true" className="mr-1.5 inline-block size-2.5 rounded-sm align-baseline"
                        style={{ background: PHASE_COLORS[phase?.phase ?? ""] ?? "transparent" }} />
                      {phase?.phase ?? "–"}{phase?.object ? ` (${label(phase.object)})` : ""}
                    </Fact>
                    {episode && <>
                      <Fact name="Source">
                        {episode.source === "scripted_demo" ? "Scripted demonstration" : "Recorded teleoperation"}
                      </Fact>
                      <Fact name="Grasp assist">{episode.grasp_assist ? "On" : "Off"}</Fact>
                      <Fact name="Length">{episode.duration.toFixed(1)} s</Fact>
                    </>}
                  </dl>
                  {episodes.length > 1 && (
                    <Select value={episodeId ?? ""} onValueChange={setEpisodeId}>
                      <SelectTrigger size="sm" aria-label="Episode" className="w-full font-mono text-xs">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {episodes.map((e) => <SelectItem key={e.id} value={e.id} className="font-mono text-xs">{e.id}</SelectItem>)}
                      </SelectContent>
                    </Select>
                  )}
                  <p className="text-xs leading-relaxed text-muted-foreground">
                    Phases and the outcome were labeled automatically from the recording. Scripted demonstrations
                    are generated by code; recordings of people teleoperating will be added here.
                  </p>
                </>
              )
            )}

            {mode === "webcam" && (
              <>
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-semibold">Webcam</h3>
                  {camera === "on" ? (
                    <Button variant="outline" size="sm" onClick={stopCamera}><CameraOff aria-hidden="true" />Stop camera</Button>
                  ) : (
                    <Button size="sm" onClick={startCamera} disabled={camera === "starting" || busy}>
                      {camera === "starting"
                        ? <><LoaderCircle className="animate-spin" aria-hidden="true" />Starting…</>
                        : <><Camera aria-hidden="true" />Start camera</>}
                    </Button>
                  )}
                </div>
                {cameraError && <p role="alert" className="text-destructive">{cameraError}</p>}
                {camera === "on" && webcamStatus && (
                  <dl className="space-y-1.5">
                    {SIDES.map((side) => {
                      const hand = webcamStatus.hands[side];
                      return (
                        <Fact key={side} name={`${side === "left" ? "Left" : "Right"} hand`}>
                          {hand.tracked ? <span className="text-success">Tracking</span> : <span className="text-muted-foreground">Not seen</span>}
                          {" · "}{hand.fist ? "Fist" : "Open"}
                        </Fact>
                      );
                    })}
                  </dl>
                )}
                {status && (
                  <>
                    {(status.holding.left || status.holding.right) && (
                      <p>Holding {label((status.holding.left ?? status.holding.right)!)}</p>
                    )}
                    <ul className="space-y-1">
                      {status.steps.map((s) => (
                        <li key={s.name} className={cn("flex items-center gap-2", s.onTarget ? "text-success" : "text-muted-foreground")}>
                          {s.onTarget ? <CircleCheck className="size-4" aria-hidden="true" /> : <Circle className="size-4" aria-hidden="true" />}
                          <span className="sr-only">{s.onTarget ? "Done:" : "Not yet:"}</span>
                          {label(s.object)} on target
                        </li>
                      ))}
                    </ul>
                    {status.complete && <Badge role="status" className="bg-success/15 text-success"><CircleCheck aria-hidden="true" />Task complete</Badge>}
                  </>
                )}
                <div className="flex flex-wrap gap-2">
                  <Button variant="outline" size="sm" disabled={camera !== "on"} onClick={() => webcamRef.current?.recenter()}
                    title="Use where your hands are now as the starting point">
                    <Crosshair aria-hidden="true" />Recenter
                  </Button>
                  <Button variant="outline" size="sm" onClick={() => controlRef.current?.reset()}>
                    <RotateCcw aria-hidden="true" />Reset
                  </Button>
                </div>

                <Separator />
                <h3 className="font-semibold">How to drive</h3>
                <ul className="list-disc space-y-1 pl-4 text-xs text-muted-foreground">
                  <li>Hold your hands up, palms toward the camera. Your left hand drives the left robot hand.</li>
                  <li>Move a hand to move that robot hand: sideways, up and down, and toward or away from the camera.</li>
                  <li>Turn your hand to turn the robot's wrist.</li>
                  <li>Make a fist to close the robot hand and grab; open it to let go.</li>
                  <li>To reposition without moving the robot, drop a hand out of view and bring it back.</li>
                </ul>
                <dl className="space-y-1 text-xs">
                  {WEBCAM_KEYS.map(([k, text]) => (
                    <div key={k} className="flex items-baseline gap-2.5">
                      <dt className="min-w-[4.5rem]"><Kbd>{k}</Kbd></dt>
                      <dd className="text-muted-foreground">{text} (click the view first)</dd>
                    </div>
                  ))}
                </dl>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  Your camera is processed in this browser only. Nothing is uploaded or saved.
                </p>
              </>
            )}

            {mode === "keyboard" && (
              <>
                <h3 className="font-semibold">Status</h3>
                {status && (
                  <>
                    <p>Controlling the <strong>{status.selected}</strong> hand
                      {status.holding.left || status.holding.right
                        ? ` · holding ${label((status.holding.left ?? status.holding.right)!)}`
                        : ""}</p>
                    <ul className="space-y-1">
                      {status.steps.map((s) => (
                        <li key={s.name} className={cn("flex items-center gap-2", s.onTarget ? "text-success" : "text-muted-foreground")}>
                          {s.onTarget ? <CircleCheck className="size-4" aria-hidden="true" /> : <Circle className="size-4" aria-hidden="true" />}
                          <span className="sr-only">{s.onTarget ? "Done:" : "Not yet:"}</span>
                          {label(s.object)} on target
                        </li>
                      ))}
                    </ul>
                    {status.complete && <Badge role="status" className="bg-success/15 text-success"><CircleCheck aria-hidden="true" />Task complete</Badge>}
                  </>
                )}
                <Button variant="outline" size="sm" onClick={() => {
                  controlRef.current?.reset();
                  canvasRef.current?.focus();
                }}><RotateCcw aria-hidden="true" />Reset</Button>

                <Separator />
                <h3 className="font-semibold">Keys</h3>
                <dl className="space-y-1 text-xs">
                  {KEYS.map(([k, text]) => (
                    <div key={k} className="flex items-baseline gap-2.5">
                      <dt className="min-w-[4.5rem]"><Kbd>{k}</Kbd></dt>
                      <dd className="text-muted-foreground">{text}</dd>
                    </div>
                  ))}
                </dl>
                <p className="text-xs leading-relaxed text-muted-foreground" title="This browser version moves each wrist directly, so the arm pose can differ from the desktop simulator; the on-target check is a live approximation of the recording labeler.">
                  Grasp assist on: a closed hand touching an object holds it. Arm poses can differ from the desktop simulator.
                </p>
              </>
            )}
          </CardContent>
        </Card>
      </div>
    </section>
  );
}

function Fact({ name, children }: { name: string; children: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-3">
      <dt className="text-muted-foreground">{name}</dt>
      <dd className="text-right">{children}</dd>
    </div>
  );
}
