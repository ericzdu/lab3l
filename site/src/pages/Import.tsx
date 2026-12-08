import { lazy, Suspense, useEffect, useRef, useState, type ReactNode } from "react";
import { CircleAlert, CircleCheck, CircleX, Download, FileUp, FolderOpen, LoaderCircle, Play, ShieldCheck, Trash2, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  download, droppedFiles, groupEpisodes, importEpisode, mergedIndex, replayFile,
  type ImportedEpisode, type PickedFile,
} from "@/lib/importEpisode";
import { cn } from "@/lib/utils";
import { SegmentTable } from "./Dataset";

// MuJoCo and three.js load only when someone opens a replay.
const EpisodePlayer = lazy(() => import("@/components/EpisodePlayer"));

// Kept while the site is open, so leaving the page and coming back keeps the list.
let kept: ImportedEpisode[] = [];

const words = (s: string) => s.replace(/_/g, " ");

function size(bytes: number) {
  return bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

export default function Import() {
  const [episodes, setEpisodes] = useState<ImportedEpisode[]>(kept);
  const [busy, setBusy] = useState<string | null>(null);
  const [problems, setProblems] = useState<string[]>([]);
  const [done, setDone] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [replaying, setReplaying] = useState<string | null>(null);
  const filesInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    kept = episodes;
  }, [episodes]);

  // webkitdirectory isn't in React's types.
  useEffect(() => {
    folderInput.current?.setAttribute("webkitdirectory", "");
  }, []);

  const add = async (files: PickedFile[]) => {
    setProblems([]);
    setDone(null);
    const { groups, ignored } = groupEpisodes(files);
    const found: string[] = [];
    if (!groups.length) {
      setProblems(["No episode.h5 file was found. Choose a recording folder, or its episode.h5 file."]);
      return;
    }
    const added: ImportedEpisode[] = [];
    for (const [i, group] of groups.entries()) {
      setBusy(`Reading ${group.h5.path} (${i + 1} of ${groups.length})…`);
      try {
        added.push(await importEpisode(group));
      } catch (e) {
        found.push(`${group.h5.path}: ${e instanceof Error ? e.message : String(e)}.`);
      }
    }
    if (ignored.length) found.push(`${ignored.length} file(s) outside any recording folder were skipped.`);
    setBusy(null);
    setProblems(found);
    setEpisodes((old) => {
      const ids = new Set(added.map((e) => e.info.id));
      for (const e of old.filter((e) => ids.has(e.info.id))) e.videos.forEach((v) => URL.revokeObjectURL(v.url));
      return [...old.filter((e) => !ids.has(e.info.id)), ...added];
    });
    if (added.length) setDone(`Imported ${added.length} episode${added.length === 1 ? "" : "s"}.`);
  };

  const remove = (key: string) => setEpisodes((old) => {
    old.find((e) => e.key === key)?.videos.forEach((v) => URL.revokeObjectURL(v.url));
    return old.filter((e) => e.key !== key);
  });

  const picked = (list: FileList | null) => {
    if (!list?.length) return;
    void add(Array.from(list).map((file) => ({ file, path: file.webkitRelativePath || file.name })));
  };

  return (
    <section className="mx-auto max-w-6xl px-6 py-14">
      <h1 className="text-4xl font-semibold tracking-tight">Import</h1>
      <p className="mt-3 max-w-2xl text-lg leading-relaxed text-muted-foreground">
        Open recordings from your computer to check them and play them back, with their camera videos.
      </p>
      <p className="mt-3 inline-flex items-center gap-2 text-sm text-muted-foreground">
        <ShieldCheck className="size-4" aria-hidden="true" />
        Files are read in this browser only. Nothing is uploaded or saved.
      </p>

      <div
        className={cn(
          "mt-8 rounded-xl border-2 border-dashed p-8 text-center transition-colors",
          dragging ? "border-primary bg-muted" : "border-input",
        )}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void droppedFiles(e.dataTransfer.items).then(add);
        }}
      >
        <FileUp className="mx-auto size-8 text-muted-foreground" aria-hidden="true" />
        <p className="mt-3 font-medium">Drop recording folders here, or choose them</p>
        <p className="mt-1 text-sm text-muted-foreground">
          A recording folder holds <code className="font-mono text-xs">episode.h5</code> (needed), and{" "}
          <code className="font-mono text-xs">episode.json</code> and{" "}
          <code className="font-mono text-xs">cam_*.mp4</code> videos if it has them.
        </p>
        <div className="mt-5 flex flex-wrap justify-center gap-2">
          <Button onClick={() => folderInput.current?.click()} disabled={!!busy}>
            <FolderOpen aria-hidden="true" />Choose a folder
          </Button>
          <Button variant="outline" onClick={() => filesInput.current?.click()} disabled={!!busy}>
            <FileUp aria-hidden="true" />Choose files
          </Button>
        </div>
        <input ref={folderInput} type="file" multiple hidden onChange={(e) => {
          picked(e.target.files);
          e.target.value = "";
        }} />
        <input ref={filesInput} type="file" multiple hidden accept=".h5,.hdf5,.json,.mp4,.webm,.mov,.m4v"
          onChange={(e) => {
            picked(e.target.files);
            e.target.value = "";
          }} />
      </div>

      <div className="mt-4 space-y-2" aria-live="polite">
        {busy && (
          <p role="status" className="inline-flex items-center gap-2 text-sm text-muted-foreground">
            <LoaderCircle className="size-4 animate-spin" aria-hidden="true" />{busy}
          </p>
        )}
        {done && !busy && <p className="text-sm text-success">{done}</p>}
      </div>
      {problems.length > 0 && (
        <div role="alert" className="mt-2 rounded-lg border border-destructive/40 p-4 text-sm">
          <p className="flex items-center gap-2 font-medium text-destructive">
            <CircleAlert className="size-4" aria-hidden="true" />Some files could not be imported
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-6 text-muted-foreground">
            {problems.map((p) => <li key={p}>{p}</li>)}
          </ul>
        </div>
      )}

      {episodes.length > 0 && (
        <>
          <h2 className="mt-12 mb-4 text-xl font-semibold tracking-tight">Imported episodes ({episodes.length})</h2>
          <div className="space-y-4">
            {episodes.map((e) => (
              <EpisodeCard key={e.key} episode={e} replaying={replaying === e.key}
                setReplaying={(on) => setReplaying(on ? e.key : null)} onRemove={() => remove(e.key)} />
            ))}
          </div>
          <AddToSite episodes={episodes} />
        </>
      )}
    </section>
  );
}

function OutcomeBadge({ outcome, reason }: { outcome: string; reason: string | null }) {
  if (outcome === "success") return <Badge className="bg-success/15 text-success"><CircleCheck aria-hidden="true" />Success</Badge>;
  if (outcome === "failure") {
    return <Badge variant="destructive"><CircleX aria-hidden="true" />Failed{reason ? `: ${words(reason)}` : ""}</Badge>;
  }
  return <Badge variant="outline">Not labeled</Badge>;
}

function EpisodeCard({ episode: e, replaying, setReplaying, onRemove }: {
  episode: ImportedEpisode; replaying: boolean; setReplaying: (on: boolean) => void; onRemove: () => void;
}) {
  const info = e.info;
  const facts: [string, ReactNode][] = [
    ["Task", words(info.task)],
    ["Source", words(info.source)],
    ["Grasp assist", info.grasp_assist ? "On" : "Off"],
    ["Length", `${info.duration.toFixed(2)} s`],
    ["Samples", `${e.samples.toLocaleString("en-US")} (${Math.round((e.samples - 1) / info.duration)} per second)`],
    ["Replay frames", `${info.frames.toLocaleString("en-US")} at ${info.fps} per second`],
    ["Joint values (nq)", String(info.nq)],
    ["Videos", e.videos.length ? e.videos.map((v) => v.camera).join(", ") : "None given"],
    ["File", `${e.folder ? `${e.folder}/` : ""}${e.fileName}, ${size(e.bytes)}`],
  ];
  if (e.created) facts.push(["Recorded", e.created]);
  if (e.operator) facts.push(["Operator", e.operator]);
  facts.push(["HDF5 groups", e.groups.join(", ")]);

  return (
    <Card className="py-5">
      <CardContent className="space-y-5 px-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="font-mono text-sm font-semibold break-all">{info.id}</h3>
            <div className="mt-2 flex flex-wrap gap-2">
              <OutcomeBadge outcome={info.outcome} reason={info.failure_reason} />
              <Badge variant="outline">{info.segments.length} phases</Badge>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" onClick={() => setReplaying(!replaying)}>
              {replaying ? <><X aria-hidden="true" />Close replay</> : <><Play aria-hidden="true" />Play replay</>}
            </Button>
            <Button size="sm" variant="outline" onClick={async () => download(`${info.id}.bin.gz`, await replayFile(e.frames))}>
              <Download aria-hidden="true" />Replay file
            </Button>
            <Button size="sm" variant="ghost" onClick={onRemove}>
              <Trash2 aria-hidden="true" />Remove<span className="sr-only"> {info.id}</span>
            </Button>
          </div>
        </div>

        <dl className="grid gap-x-8 gap-y-1.5 text-sm sm:grid-cols-2 lg:grid-cols-3">
          {facts.map(([name, value]) => (
            <div key={name} className="min-w-0">
              <dt className="text-muted-foreground">{name}</dt>
              <dd className="break-words">{value}</dd>
            </div>
          ))}
        </dl>

        {!e.labeled && (
          <p className="text-sm text-muted-foreground">
            This recording has no labels yet, so it has no phases or outcome. Run the labeler on it to add them.
          </p>
        )}

        {replaying && (
          <Suspense fallback={
            <p role="status" className="inline-flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" aria-hidden="true" />Loading the player…
            </p>
          }>
            <EpisodePlayer episode={info} frames={e.frames} videos={e.videos} />
          </Suspense>
        )}

        {info.segments.length > 0 && <SegmentTable episode={info} />}
      </CardContent>
    </Card>
  );
}

function AddToSite({ episodes }: { episodes: ImportedEpisode[] }) {
  const [working, setWorking] = useState(false);
  return (
    <div className="mt-12 rounded-lg border p-5">
      <h2 className="text-xl font-semibold tracking-tight">Add them to the site</h2>
      <p className="mt-1 text-sm text-muted-foreground">
        This page can't publish anything itself. To show these episodes on the Dataset and Demo pages for everyone:
      </p>
      <ol className="mt-4 list-decimal space-y-2 pl-6 text-sm">
        <li>Download each episode's replay file with its <strong>Replay file</strong> button.</li>
        <li>
          Download the site's episode list with these episodes added:{" "}
          <Button size="sm" variant="outline" className="ml-1" disabled={working} onClick={async () => {
            setWorking(true);
            try {
              download("index.json", new Blob([await mergedIndex(episodes.map((e) => e.info))], { type: "application/json" }));
            } finally {
              setWorking(false);
            }
          }}>
            <Download aria-hidden="true" />index.json
          </Button>
        </li>
        <li>
          Put all of them in <code className="font-mono text-xs">site/public/sim/episodes/</code>, replacing index.json,
          and open a pull request.
        </li>
      </ol>
      <p className="mt-4 text-xs text-muted-foreground">
        The files are the same as{" "}
        <code className="font-mono">shadow-hand-teleop/scripts/export_web_episodes.py</code> writes. Camera videos are
        not added to the site.
      </p>
    </div>
  );
}
