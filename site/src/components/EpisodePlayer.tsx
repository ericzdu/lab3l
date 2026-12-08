import { useEffect, useMemo, useRef, useState } from "react";
import { LoaderCircle, Pause, Play } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { motionReduced } from "@/lib/preferences";
import { cn } from "@/lib/utils";
import { loadEpisodeFrames, loadScene, type LoadedScene } from "../sim/loader";
import { SceneRenderer } from "../sim/renderer";
import { PHASE_COLORS, phaseInk, type EpisodeInfo } from "../sim/types";
import type { ImportedVideo } from "@/lib/importEpisode";

const SPEEDS = [0.5, 1, 2];

/** Where a camera video should be at replay time t (its frames carry their sim time). */
function videoTime(video: ImportedVideo, t: number) {
  const ft = video.frameTime;
  if (!ft || !ft.length || !video.fps) return t;
  let lo = 0, hi = ft.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ft[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return (lo + 0.5) / video.fps;
}

/**
 * The MuJoCo replay of one recorded episode. Frames come from the site's
 * episodes/ folder unless given (imported recordings); camera videos, if any,
 * follow the replay.
 */
export default function EpisodePlayer({ episode, frames: givenFrames, videos = [] }: {
  episode: EpisodeInfo; frames?: Float32Array; videos?: ImportedVideo[];
}) {
  const videoEls = useRef<(HTMLVideoElement | null)[]>([]);
  const videosRef = useRef(videos);
  videosRef.current = videos;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SceneRenderer | null>(null);
  const sceneRef = useRef<LoadedScene | null>(null);
  const framesRef = useRef<Float32Array | null>(null);
  const startPlaying = useMemo(() => !motionReduced(), []);
  const playRef = useRef({ time: 0, playing: startPlaying, speed: 1 });

  const [loading, setLoading] = useState<string | null>("Loading MuJoCo…");
  const [error, setError] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(startPlaying);
  const [speed, setSpeed] = useState(1);

  // Scene, frames and the draw loop, all for this one episode.
  useEffect(() => {
    let cancelled = false;
    let frame = 0;
    try {
      rendererRef.current = new SceneRenderer(canvasRef.current!);
    } catch {
      setError("This browser can't show 3D graphics (WebGL is unavailable).");
      return;
    }
    if (typeof WebAssembly === "undefined") {
      setError("This browser can't run the simulation (WebAssembly is unavailable).");
      return;
    }
    Promise.all([
      loadScene(episode.task, (done, total) => !cancelled && setLoading(`Loading the scene… ${done} / ${total} files`)),
      givenFrames ? Promise.resolve(givenFrames) : loadEpisodeFrames(episode),
    ])
      .then(([scene, frames]) => {
        if (cancelled) {
          scene.data.delete();
          scene.model.delete();
          return;
        }
        sceneRef.current = scene;
        framesRef.current = frames;
        rendererRef.current!.build(scene.model);
        rendererRef.current!.setView(scene.meta.cameras.operator);
        setLoading(null);
      })
      .catch((e: unknown) => !cancelled && setError(`The replay failed to load: ${e instanceof Error ? e.message : e}`));

    let last = performance.now();
    let lastUi = 0;
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      const scene = sceneRef.current, frames = framesRef.current, renderer = rendererRef.current;
      if (!scene || !frames || !renderer) return;
      const play = playRef.current;
      if (play.playing) play.time = (play.time + dt * play.speed) % episode.duration;
      const k = Math.min(episode.frames - 1, Math.floor(play.time * episode.fps));
      scene.data.qpos.set(frames.subarray(k * episode.nq, (k + 1) * episode.nq));
      scene.mj.mj_kinematics(scene.model, scene.data);
      renderer.render(scene.data);
      videosRef.current.forEach((video, i) => {
        const el = videoEls.current[i];
        if (!el || el.readyState < 1) return;
        const target = Math.min(videoTime(video, play.time), el.duration || Infinity);
        if (play.playing) {
          el.playbackRate = play.speed;
          if (el.paused) el.play().catch(() => {});
          if (Math.abs(el.currentTime - target) > 0.3) el.currentTime = target;
        } else {
          if (!el.paused) el.pause();
          if (!el.seeking && Math.abs(el.currentTime - target) > 0.02) el.currentTime = target;
        }
      });
      if (now - lastUi > 100) {
        setTime(play.time);
        lastUi = now;
      }
    };
    frame = requestAnimationFrame(tick);

    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
      rendererRef.current?.dispose();
      rendererRef.current = null;
      sceneRef.current?.data.delete();
      sceneRef.current?.model.delete();
      sceneRef.current = null;
      framesRef.current = null;
    };
  }, [episode, givenFrames]);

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

  const phase = episode.segments.find((s) => time >= s.start && time < s.end);

  return (
    <div className="space-y-2.5">
      <div className="relative overflow-hidden rounded-lg border bg-muted">
        <canvas ref={canvasRef} tabIndex={0} aria-label={`Simulation replay of ${episode.id}`}
          className="block aspect-video max-h-[60vh] w-full outline-none" />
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
        <div className="absolute top-2.5 right-2.5 flex gap-1.5">
          <Button size="xs" variant="secondary" className="border bg-background/80 backdrop-blur" onClick={() => view("operator")}>
            Operator view
          </Button>
          <Button size="xs" variant="secondary" className="border bg-background/80 backdrop-blur" onClick={() => view("overview")}>
            Overview
          </Button>
        </div>
        {phase && !loading && !error && (
          <span className="absolute bottom-2.5 left-2.5 rounded-md border bg-background/80 px-2 py-0.5 font-mono text-xs backdrop-blur">
            {phase.phase}{phase.object ? ` · ${phase.object.replace(/_/g, " ")}` : ""}
          </span>
        )}
      </div>

      {videos.length > 0 && (
        <div className="grid gap-2.5 sm:grid-cols-2">
          {videos.map((v, i) => (
            <figure key={v.url} className="overflow-hidden rounded-lg border bg-muted">
              <video ref={(el) => { videoEls.current[i] = el; }} src={v.url} muted playsInline preload="auto"
                aria-label={`${v.camera} camera video`} className="block aspect-video w-full bg-black" />
              <figcaption className="px-2.5 py-1.5 text-xs text-muted-foreground">
                Camera: {v.camera} <span className="font-mono">({v.fileName})</span>
                {!v.frameTime && " · no frame times in the recording, timing is approximate"}
              </figcaption>
            </figure>
          ))}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-3">
        <Button size="icon" className="rounded-full" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
          {playing ? <Pause className="fill-current" aria-hidden="true" /> : <Play className="fill-current" aria-hidden="true" />}
        </Button>
        <Slider className="min-w-32 flex-1" min={0} max={episode.duration} step={0.01} value={[time]}
          onValueChange={([value]) => seek(value)} thumbLabel="Replay position"
          valueText={`${time.toFixed(1)} of ${episode.duration.toFixed(1)} seconds`} />
        <span aria-hidden="true" className="font-mono text-xs text-muted-foreground tabular-nums">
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

      {/* The phase table below carries the same information as text. */}
      <div className="relative h-8 overflow-hidden rounded-md bg-background" aria-hidden="true">
        {episode.segments.map((s, i) => (
          <div key={i} className="absolute inset-y-0.5 overflow-hidden rounded-sm border-r-2 border-background"
            style={{
              left: `${(s.start / episode.duration) * 100}%`,
              width: `${((s.end - s.start) / episode.duration) * 100}%`,
              background: PHASE_COLORS[s.phase] ?? "#5f737a",
            }}>
            <span className="px-1.5 font-mono text-[10px] leading-7 font-semibold whitespace-nowrap" style={{ color: phaseInk(s.phase) }}>
              {s.phase}
            </span>
          </div>
        ))}
        <div className="absolute inset-y-0 w-0.5 bg-foreground" style={{ left: `${(time / episode.duration) * 100}%` }} />
      </div>
    </div>
  );
}
