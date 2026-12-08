import { Fragment, lazy, Suspense, useEffect, useId, useMemo, useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronRight, CircleCheck, CircleX, Download, Info, LoaderCircle, Play, SquareArrowOutUpRight, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { PHASE_COLORS, phaseInk, type EpisodeInfo, type Segment } from "../sim/types";

// MuJoCo and three.js load only when someone opens a replay.
const EpisodePlayer = lazy(() => import("@/components/EpisodePlayer"));

// Every number on this page is computed from the episodes exported for the site
// (site/public/sim/episodes/index.json, written by export_web_episodes.py), so it
// updates by itself when the team exports more recordings. Every field of every
// episode, down to each labeled phase segment, is shown or downloadable.
const INDEX_URL = `${import.meta.env.BASE_URL}sim/episodes/index.json`;

const TASK_NAMES: Record<string, string> = {
  set_the_table_real: "Set the table",
  cup_to_tray: "Cup to tray",
  sam_apple_to_plate: "SAM 3D apple to plate",
};
// The labeler's phase order (episode_labels.py).
const PHASES = ["idle", "reach", "grasp", "lift", "transport", "place", "release", "retreat", "recover"];

const RECORDING = [
  ["time/", "Simulation and wall-clock time, one sample per physics step (about 100 Hz)."],
  ["robot/", "Joint positions, velocities and commands; actual and target wrist pose; reach error."],
  ["input/", "Raw Vision Pro tracking: wrist transform, 25-joint finger skeleton, arm skeleton, retargeted finger targets."],
  ["scene/", "Pose and velocity of every object on the table."],
  ["contacts/", "Hand–object contact per finger group, contact forces, object–table and hand–hand contacts."],
  ["assist/", "When the optional grasp assist was holding an object, per hand."],
  ["video/", "Operator and overview camera videos, with the sample each frame belongs to."],
  ["labels/", "Phase of every sample, plus phase segments, events and the success or failure outcome."],
];

const taskName = (task: string) => TASK_NAMES[task] ?? task.replaceAll("_", " ");
const words = (s: string) => s.replaceAll("_", " ");
const seconds = (s: number) => (s >= 90 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(1)} s`);
// Recorder sources (episode_recorder.py): scripted_demo, keyboard, live (Vision Pro).
const SOURCE_NAMES: Record<string, string> = { scripted_demo: "Scripted", keyboard: "Keyboard", live: "Vision Pro" };
const sourceName = (source: string | null) => (source ? SOURCE_NAMES[source] ?? words(source) : "Unknown");
const percent = (part: number, whole: number) => (whole ? `${Math.round((part / whole) * 100)}%` : "–");
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

type SortKey = "id" | "task" | "source" | "outcome" | "grasp_assist" | "segments" | "duration";
type Filters = { query: string; task: string; source: string; outcome: string };
const NO_FILTERS: Filters = { query: "", task: "all", source: "all", outcome: "all" };

export default function Dataset() {
  const [episodes, setEpisodes] = useState<EpisodeInfo[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    fetch(INDEX_URL)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: { episodes: EpisodeInfo[] }) => setEpisodes(d.episodes))
      .catch(() => setFailed(true));
  }, []);

  return (
    <section className="mx-auto max-w-6xl px-6 py-12">
      <h1 className="text-4xl font-semibold tracking-tight">Dataset</h1>
      <p className="mt-3 max-w-2xl text-lg leading-relaxed text-muted-foreground">
        Every demonstration lab3l has published: how many, for which tasks, how often they succeed, and how
        the time in each attempt is spent.
      </p>
      {failed ? (
        <p role="alert" className="mt-10 text-sm text-destructive">The episode list could not be loaded. Try reloading the page.</p>
      ) : !episodes ? (
        <p role="status" className="mt-10 inline-flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin" aria-hidden="true" />Loading the episodes…
        </p>
      ) : episodes.length === 0 ? (
        <p className="mt-10 text-muted-foreground">No episodes have been published yet.</p>
      ) : (
        <Explorer all={episodes} />
      )}
    </section>
  );
}

function Explorer({ all }: { all: EpisodeInfo[] }) {
  const [filters, setFilters] = useState(NO_FILTERS);
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "id", dir: 1 });

  const tasks = useMemo(() => [...new Set(all.map((e) => e.task))].sort(), [all]);
  const sources = useMemo(() => [...new Set(all.map((e) => e.source ?? "unknown"))].sort(), [all]);

  const episodes = useMemo(() => {
    const q = filters.query.trim().toLowerCase();
    return all.filter((e) =>
      (filters.task === "all" || e.task === filters.task) &&
      (filters.source === "all" || (e.source ?? "unknown") === filters.source) &&
      (filters.outcome === "all" || (filters.outcome === "success") === (e.outcome === "success")) &&
      (!q || [e.id, e.task, taskName(e.task), e.failure_reason ?? "",
        ...e.segments.flatMap((s) => [s.phase, s.object ?? ""])].some((v) => v.toLowerCase().includes(q))));
  }, [all, filters]);

  const sorted = useMemo(() => {
    const value = (e: EpisodeInfo): string | number =>
      sort.key === "segments" ? e.segments.length : sort.key === "grasp_assist" ? Number(e.grasp_assist) :
      sort.key === "task" ? taskName(e.task) : (e[sort.key] as string | number);
    return [...episodes].sort((a, b) => {
      const x = value(a), y = value(b);
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir;
    });
  }, [episodes, sort]);

  const filtered = episodes.length !== all.length;
  const scriptedOnly = all.every((e) => e.source === "scripted_demo");

  return (
    <div className="mt-8 space-y-12">
      {scriptedOnly && (
        <div className="flex gap-3 rounded-lg border bg-muted/50 p-4 text-sm">
          <Info className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
          <p className="leading-relaxed text-muted-foreground">
            <span className="font-medium text-foreground">These are scripted demonstrations, not recordings of people.</span>{" "}
            They are generated by code to test the recording and labeling pipeline. The team's Vision Pro
            teleoperation recordings will be added here once they pass the quality audit.
          </p>
        </div>
      )}

      <FilterBar filters={filters} setFilters={setFilters} tasks={tasks} sources={sources}
        shown={episodes.length} total={all.length} all={all} />

      {episodes.length === 0 ? (
        <p className="text-muted-foreground">No episodes match these filters.</p>
      ) : (
        <>
          <Summary episodes={episodes} filtered={filtered} />
          <ByTask episodes={episodes} />
          <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
            <PhaseTime episodes={episodes} />
            <div className="space-y-10">
              <Failures episodes={episodes} />
              <HandsAndObjects episodes={episodes} />
            </div>
          </div>
          <EpisodeTable episodes={sorted} sort={sort} setSort={setSort} />
        </>
      )}

      <RecordingContents />
    </div>
  );
}

/* Filters and downloads ---------------------------------------------------- */

function FilterBar({ filters, setFilters, tasks, sources, shown, total, all }: {
  filters: Filters; setFilters: (f: Filters) => void; tasks: string[]; sources: string[];
  shown: number; total: number; all: EpisodeInfo[];
}) {
  const id = useId();
  const set = (change: Partial<Filters>) => setFilters({ ...filters, ...change });
  const active = JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-48 flex-1 space-y-1.5">
          <Label htmlFor={`${id}-q`}>Search</Label>
          <Input id={`${id}-q`} type="search" placeholder="Episode, task, phase or object" value={filters.query}
            onChange={(e) => set({ query: e.target.value })} />
        </div>
        <FilterSelect label="Task" value={filters.task} onChange={(task) => set({ task })}
          options={tasks.map((t) => [t, taskName(t)])} />
        <FilterSelect label="Source" value={filters.source} onChange={(source) => set({ source })}
          options={sources.map((s) => [s, sourceName(s)])} />
        <FilterSelect label="Outcome" value={filters.outcome} onChange={(outcome) => set({ outcome })}
          options={[["success", "Success"], ["failed", "Failed"]]} />
        {active && <Button variant="ghost" onClick={() => setFilters(NO_FILTERS)}>Clear filters</Button>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p role="status" className="text-sm text-muted-foreground">
          {shown === total ? `Showing all ${total} episodes.` : `Showing ${shown} of ${total} episodes.`}
        </p>
        <div className="flex flex-wrap gap-2">
          <Button asChild variant="outline" size="sm">
            <a href={INDEX_URL} download="lab3l-episodes.json"><Download aria-hidden="true" />All data (JSON)</a>
          </Button>
          <Button variant="outline" size="sm" onClick={() => downloadCsv("lab3l-episodes.csv", episodeRows(all))}>
            <Download aria-hidden="true" />Episodes (CSV)
          </Button>
          <Button variant="outline" size="sm" onClick={() => downloadCsv("lab3l-phases.csv", segmentRows(all))}>
            <Download aria-hidden="true" />Phases (CSV)
          </Button>
        </div>
      </div>
    </div>
  );
}

function FilterSelect({ label, value, onChange, options }: {
  label: string; value: string; onChange: (v: string) => void; options: string[][];
}) {
  const id = useId();
  return (
    <div className="space-y-1.5">
      <Label id={id}>{label}</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger aria-labelledby={id} className="min-w-40">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="all">All</SelectItem>
          {options.map(([v, text]) => <SelectItem key={v} value={v}>{text}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}

function episodeRows(episodes: EpisodeInfo[]) {
  return [
    ["id", "task", "source", "outcome", "failure_reason", "grasp_assist", "duration_s", "fps", "frames", "nq", "segments"],
    ...episodes.map((e) => [e.id, e.task, e.source, e.outcome, e.failure_reason ?? "", e.grasp_assist, e.duration,
      e.fps, e.frames, e.nq, e.segments.length]),
  ];
}

function segmentRows(episodes: EpisodeInfo[]) {
  return [
    ["episode_id", "task", "index", "phase", "start_s", "end_s", "duration_s", "side", "object"],
    ...episodes.flatMap((e) => e.segments.map((s, i) => [e.id, e.task, i + 1, s.phase, s.start, s.end,
      +(s.end - s.start).toFixed(3), s.side ?? "", s.object ?? ""])),
  ];
}

function downloadCsv(name: string, rows: unknown[][]) {
  const cell = (v: unknown) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const blob = new Blob([rows.map((r) => r.map(cell).join(",")).join("\n") + "\n"], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* Summary ------------------------------------------------------------------- */

function Summary({ episodes, filtered }: { episodes: EpisodeInfo[]; filtered: boolean }) {
  const scripted = episodes.filter((e) => e.source === "scripted_demo").length;
  const succeeded = episodes.filter((e) => e.outcome === "success").length;
  const total = sum(episodes.map((e) => e.duration));
  const frames = sum(episodes.map((e) => e.frames));
  const tasks = new Set(episodes.map((e) => e.task));
  return (
    <div>
      <SectionTitle title={filtered ? "Summary of the filtered episodes" : "Summary"} />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Episodes" value={String(episodes.length)}
          note={`${scripted} scripted · ${episodes.length - scripted} recorded by people`} />
        <Stat label="Succeeded" value={percent(succeeded, episodes.length)}
          note={`${succeeded} of ${episodes.length}, labeled automatically`} />
        <Stat label="Recorded time" value={seconds(total)}
          note={`${seconds(total / episodes.length)} per episode · ${frames.toLocaleString("en-US")} replay frames`} />
        <Stat label="Tasks" value={String(tasks.size)} note={[...tasks].map(taskName).join(", ")} />
      </div>
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <Card className="gap-1 py-5">
      <CardHeader className="px-5">
        <CardDescription>{label}</CardDescription>
        <CardTitle className="text-3xl font-semibold tabular-nums">{value}</CardTitle>
      </CardHeader>
      <CardContent className="px-5 text-xs text-muted-foreground">{note}</CardContent>
    </Card>
  );
}

function SectionTitle({ title, note, id }: { title: string; note?: ReactNode; id?: string }) {
  return (
    <div className="mb-4">
      <h2 id={id} className="text-xl font-semibold tracking-tight">{title}</h2>
      {note && <p className="mt-1 text-sm text-muted-foreground">{note}</p>}
    </div>
  );
}

/* By task -------------------------------------------------------------------- */

function ByTask({ episodes }: { episodes: EpisodeInfo[] }) {
  const rows = [...new Set(episodes.map((e) => e.task))].sort().map((task) => {
    const own = episodes.filter((e) => e.task === task);
    const time = sum(own.map((e) => e.duration));
    return {
      task, count: own.length, time,
      succeeded: own.filter((e) => e.outcome === "success").length,
      assisted: own.filter((e) => e.grasp_assist).length,
      segments: sum(own.map((e) => e.segments.length)),
      grasps: sum(own.map((e) => e.segments.filter((s) => s.phase === "grasp").length)),
    };
  });
  return (
    <div>
      <SectionTitle title="By task" />
      <div className="rounded-lg border">
        <Table>
          <TableCaption className="sr-only">Episodes, outcomes and time for each task</TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead scope="col" className="pl-4">Task</TableHead>
              <TableHead scope="col" className="text-right">Episodes</TableHead>
              <TableHead scope="col" className="text-right">Succeeded</TableHead>
              <TableHead scope="col" className="text-right">Total time</TableHead>
              <TableHead scope="col" className="text-right">Average length</TableHead>
              <TableHead scope="col" className="text-right">Phases per episode</TableHead>
              <TableHead scope="col" className="text-right">Grasps per episode</TableHead>
              <TableHead scope="col" className="pr-4 text-right">Grasp assist</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((t) => (
              <TableRow key={t.task}>
                <TableHead scope="row" className="pl-4 font-medium text-foreground">{taskName(t.task)}</TableHead>
                <TableCell className="text-right tabular-nums">{t.count}</TableCell>
                <TableCell className="text-right tabular-nums">{t.succeeded} of {t.count}</TableCell>
                <TableCell className="text-right tabular-nums">{seconds(t.time)}</TableCell>
                <TableCell className="text-right tabular-nums">{seconds(t.time / t.count)}</TableCell>
                <TableCell className="text-right tabular-nums">{(t.segments / t.count).toFixed(1)}</TableCell>
                <TableCell className="text-right tabular-nums">{(t.grasps / t.count).toFixed(1)}</TableCell>
                <TableCell className="pr-4 text-right tabular-nums">{t.assisted} of {t.count}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}

/* Phase time ---------------------------------------------------------------- */

function PhaseTime({ episodes }: { episodes: EpisodeInfo[] }) {
  const id = useId();
  const total = sum(episodes.map((e) => e.duration));
  const rows = PHASES.map((phase) => {
    const segments = episodes.flatMap((e) => e.segments.filter((s) => s.phase === phase));
    const time = sum(segments.map((s) => s.end - s.start));
    return {
      phase, time, share: time / total, count: segments.length,
      episodes: episodes.filter((e) => e.segments.some((s) => s.phase === phase)).length,
    };
  }).filter((r) => r.count > 0);
  const max = Math.max(...rows.map((r) => r.share));

  return (
    <div>
      <SectionTitle id={id} title="Time in each phase"
        note="Share of all recorded time, from the automatic phase labels. Hover or focus a row for details." />
      <ul aria-labelledby={id} className="space-y-1">
        {rows.map((r) => (
          <li key={r.phase} tabIndex={0}
            className="group relative grid cursor-default grid-cols-[5.5rem_minmax(0,1fr)_3rem] items-center gap-3 rounded-md px-1 py-1.5 text-sm outline-none hover:bg-muted/60 focus-visible:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring">
            <span>{r.phase}</span>
            <span className="h-3" aria-hidden="true">
              <span className="block h-full rounded-r-[4px] bg-chart-1" style={{ width: `${(r.share / max) * 100}%` }} />
            </span>
            <span className="text-right tabular-nums text-muted-foreground">{Math.round(r.share * 100)}%</span>
            <span className="sr-only">
              {`, ${seconds(r.time)} in ${r.count} segments, in ${r.episodes} of ${episodes.length} episodes`}
            </span>
            <span aria-hidden="true" className="pointer-events-none invisible absolute bottom-full left-1 right-1 z-10 mb-1 rounded-md border bg-popover px-2.5 py-1.5 text-xs sm:right-auto sm:left-24 sm:whitespace-nowrap text-popover-foreground shadow-md group-hover:visible group-focus-visible:visible">
              <span className="font-medium">{r.phase}</span> · {seconds(r.time)} · {r.count} segments · in {r.episodes} of {episodes.length} episodes
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/* Failures, hands and objects ---------------------------------------------- */

function Failures({ episodes }: { episodes: EpisodeInfo[] }) {
  const failures = new Map<string, number>();
  for (const e of episodes) {
    if (e.outcome !== "success") {
      const reason = e.failure_reason ?? "no reason recorded";
      failures.set(reason, (failures.get(reason) ?? 0) + 1);
    }
  }
  return (
    <div>
      <SectionTitle title="Where attempts fail" />
      {failures.size === 0 ? (
        <p className="text-sm text-muted-foreground">
          No failed attempts among these episodes. Failure reasons, such as dropping an object outside the
          target or never lifting it, are counted here.
        </p>
      ) : (
        <ul className="divide-y rounded-lg border text-sm">
          {[...failures.entries()].sort((a, b) => b[1] - a[1]).map(([reason, n]) => (
            <li key={reason} className="flex justify-between px-4 py-2.5">
              <span>{words(reason)}</span>
              <span className="tabular-nums text-muted-foreground">{n} of {episodes.length}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function HandsAndObjects({ episodes }: { episodes: EpisodeInfo[] }) {
  const segments = episodes.flatMap((e) => e.segments);
  const active = segments.filter((s) => s.side);
  const activeTime = sum(active.map((s) => s.end - s.start));
  const sides = ["left", "right"].map((side) => {
    const own = active.filter((s) => s.side === side);
    return { side, time: sum(own.map((s) => s.end - s.start)), grasps: own.filter((s) => s.phase === "grasp").length };
  });
  const objects = [...new Set(segments.map((s) => s.object).filter((o): o is string => !!o))].sort().map((object) => {
    const own = segments.filter((s) => s.object === object);
    return {
      object,
      grasps: own.filter((s) => s.phase === "grasp").length,
      time: sum(own.map((s) => s.end - s.start)),
      episodes: episodes.filter((e) => e.segments.some((s) => s.object === object)).length,
    };
  });

  return (
    <div className="space-y-6">
      <div>
        <SectionTitle title="Hands" note="Time each hand was the one acting, from the phase labels." />
        <div className="rounded-lg border">
          <Table>
            <TableCaption className="sr-only">Acting time and grasps per hand</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead scope="col" className="pl-4">Hand</TableHead>
                <TableHead scope="col" className="text-right">Acting time</TableHead>
                <TableHead scope="col" className="pr-4 text-right">Grasps</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sides.map((s) => (
                <TableRow key={s.side}>
                  <TableHead scope="row" className="pl-4 font-medium text-foreground capitalize">{s.side}</TableHead>
                  <TableCell className="text-right tabular-nums">{seconds(s.time)} ({percent(s.time, activeTime)})</TableCell>
                  <TableCell className="pr-4 text-right tabular-nums">{s.grasps}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </div>
      {objects.length > 0 && (
        <div>
          <SectionTitle title="Objects" note="Objects named in the phase labels." />
          <div className="rounded-lg border">
            <Table>
              <TableCaption className="sr-only">Grasps and handling time per object</TableCaption>
              <TableHeader>
                <TableRow>
                  <TableHead scope="col" className="pl-4">Object</TableHead>
                  <TableHead scope="col" className="text-right">Episodes</TableHead>
                  <TableHead scope="col" className="text-right">Grasps</TableHead>
                  <TableHead scope="col" className="pr-4 text-right">Time</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {objects.map((o) => (
                  <TableRow key={o.object}>
                    <TableHead scope="row" className="pl-4 font-medium text-foreground">{words(o.object)}</TableHead>
                    <TableCell className="text-right tabular-nums">{o.episodes}</TableCell>
                    <TableCell className="text-right tabular-nums">{o.grasps}</TableCell>
                    <TableCell className="pr-4 text-right tabular-nums">{seconds(o.time)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </div>
      )}
    </div>
  );
}

/* Episodes ------------------------------------------------------------------ */

const COLUMNS: { key: SortKey; label: string; align?: "right" }[] = [
  { key: "id", label: "Episode" },
  { key: "task", label: "Task" },
  { key: "source", label: "Source" },
  { key: "outcome", label: "Outcome" },
  { key: "grasp_assist", label: "Grasp assist" },
  { key: "segments", label: "Phases", align: "right" },
  { key: "duration", label: "Length", align: "right" },
];

function EpisodeTable({ episodes, sort, setSort }: {
  episodes: EpisodeInfo[]; sort: { key: SortKey; dir: 1 | -1 }; setSort: (s: { key: SortKey; dir: 1 | -1 }) => void;
}) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const toggle = (id: string) => setOpen((old) => {
    const next = new Set(old);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return next;
  });
  const allOpen = episodes.every((e) => open.has(e.id));
  // One replay at a time: each one is a full 3D scene.
  const [replaying, setReplaying] = useState<string | null>(null);

  return (
    <div>
      <div className="flex flex-wrap items-end justify-between gap-3">
        <SectionTitle title="Episodes"
          note="Open an episode to see every labeled phase and play its replay. Sort by any column." />
        <Button variant="outline" size="sm" className="mb-4"
          onClick={() => setOpen(allOpen ? new Set() : new Set(episodes.map((e) => e.id)))}>
          {allOpen ? "Close all" : "Open all"}
        </Button>
      </div>
      <div className="rounded-lg border">
        <Table>
          <TableCaption className="sr-only">
            Episodes, sorted by {COLUMNS.find((c) => c.key === sort.key)!.label.toLowerCase()},{" "}
            {sort.dir === 1 ? "ascending" : "descending"}
          </TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead scope="col" className="w-10 pl-2"><span className="sr-only">Details</span></TableHead>
              {COLUMNS.map((c) => {
                const current = sort.key === c.key;
                const Icon = !current ? ArrowUpDown : sort.dir === 1 ? ArrowUp : ArrowDown;
                return (
                  <TableHead key={c.key} scope="col" className={cn(c.align === "right" && "text-right", c.key === "duration" && "pr-2")}
                    aria-sort={current ? (sort.dir === 1 ? "ascending" : "descending") : undefined}>
                    <Button variant="ghost" size="xs" className={cn("-mx-2 font-medium", !current && "text-muted-foreground")}
                      onClick={() => setSort({ key: c.key, dir: current ? (sort.dir === 1 ? -1 : 1) : 1 })}>
                      {c.label}<Icon aria-hidden="true" />
                    </Button>
                  </TableHead>
                );
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {episodes.map((e) => {
              const expanded = open.has(e.id);
              const detailsId = `details-${e.id}`;
              return (
                <Fragment key={e.id}>
                  <TableRow className={cn(expanded && "border-b-0 bg-muted/40")}>
                    <TableCell className="pl-2">
                      <Button variant="ghost" size="icon" className="size-7" aria-expanded={expanded} aria-controls={detailsId}
                        onClick={() => toggle(e.id)}>
                        <ChevronRight aria-hidden="true" className={cn("transition-transform", expanded && "rotate-90")} />
                        <span className="sr-only">{expanded ? "Hide" : "Show"} details for {e.id}</span>
                      </Button>
                    </TableCell>
                    <TableCell className="font-mono text-xs">{e.id}</TableCell>
                    <TableCell>{taskName(e.task)}</TableCell>
                    <TableCell>{sourceName(e.source)}</TableCell>
                    <TableCell><Outcome episode={e} /></TableCell>
                    <TableCell>{e.grasp_assist ? "On" : "Off"}</TableCell>
                    <TableCell className="text-right tabular-nums">{e.segments.length}</TableCell>
                    <TableCell className="pr-4 text-right tabular-nums">{seconds(e.duration)}</TableCell>
                  </TableRow>
                  {expanded && (
                    <TableRow id={detailsId} className="bg-muted/40 hover:bg-muted/40">
                      <TableCell colSpan={COLUMNS.length + 1} className="px-4 pt-1 pb-5 whitespace-normal">
                        <EpisodeDetails episode={e} replaying={replaying === e.id}
                          setReplaying={(on) => setReplaying(on ? e.id : null)} />
                      </TableCell>
                    </TableRow>
                  )}
                </Fragment>
              );
            })}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}

function Outcome({ episode: e }: { episode: EpisodeInfo }) {
  return e.outcome === "success" ? (
    <Badge className="bg-success/15 text-success"><CircleCheck aria-hidden="true" />Success</Badge>
  ) : (
    <Badge variant="destructive">
      <CircleX aria-hidden="true" />Failed{e.failure_reason ? `: ${words(e.failure_reason)}` : ""}
    </Badge>
  );
}

function EpisodeDetails({ episode: e, replaying, setReplaying }: {
  episode: EpisodeInfo; replaying: boolean; setReplaying: (on: boolean) => void;
}) {
  const facts: [string, ReactNode][] = [
    ["Task", `${taskName(e.task)} (${e.task})`],
    ["Source", `${sourceName(e.source)} (${e.source})`],
    ["Outcome", e.outcome],
    ["Failure reason", e.failure_reason ? words(e.failure_reason) : "None"],
    ["Grasp assist", e.grasp_assist ? "On" : "Off"],
    ["Length", `${e.duration.toFixed(2)} s`],
    ["Replay rate", `${e.fps} frames per second`],
    ["Replay frames", e.frames.toLocaleString("en-US")],
    ["Joint values per frame (nq)", String(e.nq)],
  ];
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <dl className="grid flex-1 gap-x-8 gap-y-1.5 text-sm sm:grid-cols-2 lg:grid-cols-3">
          {facts.map(([name, value]) => (
            <div key={name} className="flex justify-between gap-3 sm:block">
              <dt className="text-muted-foreground">{name}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
        <div className="flex flex-wrap gap-2">
          <Button size="sm" onClick={() => setReplaying(!replaying)}>
            {replaying ? <><X aria-hidden="true" />Close replay</> : <><Play aria-hidden="true" />Play replay</>}
          </Button>
          <Button asChild size="sm" variant="outline">
            <a href={`#/demo?episode=${encodeURIComponent(e.id)}`}><SquareArrowOutUpRight aria-hidden="true" />Open in the demo</a>
          </Button>
        </div>
      </div>

      {replaying ? (
        <div>
          <h3 className="mb-2 text-sm font-medium">Replay</h3>
          <Suspense fallback={
            <p role="status" className="inline-flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" aria-hidden="true" />Loading the player…
            </p>
          }>
            <EpisodePlayer episode={e} />
          </Suspense>
        </div>
      ) : (
      <div>
        <h3 className="mb-2 text-sm font-medium">Phase timeline</h3>
        {/* The table below carries the same information as text. */}
        <div aria-hidden="true" className="relative h-8 overflow-hidden rounded-md bg-background">
          {e.segments.map((s, i) => (
            <div key={i} className="absolute inset-y-0.5 overflow-hidden rounded-sm border-r-2 border-background"
              style={{
                left: `${(s.start / e.duration) * 100}%`,
                width: `${((s.end - s.start) / e.duration) * 100}%`,
                background: PHASE_COLORS[s.phase] ?? "#5f737a",
              }}>
              <span className="px-1.5 font-mono text-[10px] leading-7 font-semibold whitespace-nowrap" style={{ color: phaseInk(s.phase) }}>
                {s.phase}
              </span>
            </div>
          ))}
        </div>
        <div className="mt-1 flex justify-between font-mono text-xs text-muted-foreground" aria-hidden="true">
          <span>0 s</span><span>{e.duration.toFixed(1)} s</span>
        </div>
      </div>
      )}

      <SegmentTable episode={e} />
    </div>
  );
}

export function SegmentTable({ episode: e }: { episode: EpisodeInfo }) {
  const row = (s: Segment, i: number) => (
    <TableRow key={i} className="hover:bg-transparent">
      <TableCell className="tabular-nums text-muted-foreground">{i + 1}</TableCell>
      <TableHead scope="row" className="font-normal text-foreground">
        <span aria-hidden="true" className="mr-2 inline-block size-2.5 rounded-sm align-baseline" style={{ background: PHASE_COLORS[s.phase] ?? "#5f737a" }} />
        {s.phase}
      </TableHead>
      <TableCell className="text-right tabular-nums">{s.start.toFixed(2)} s</TableCell>
      <TableCell className="text-right tabular-nums">{s.end.toFixed(2)} s</TableCell>
      <TableCell className="text-right tabular-nums">{(s.end - s.start).toFixed(2)} s</TableCell>
      <TableCell className="capitalize">{s.side ?? "–"}</TableCell>
      <TableCell>{s.object ? words(s.object) : "–"}</TableCell>
    </TableRow>
  );
  return (
    <div className="rounded-md border bg-background">
      <Table>
        <TableCaption className="sr-only">Labeled phases of {e.id}</TableCaption>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead scope="col">#</TableHead>
            <TableHead scope="col">Phase</TableHead>
            <TableHead scope="col" className="text-right">Start</TableHead>
            <TableHead scope="col" className="text-right">End</TableHead>
            <TableHead scope="col" className="text-right">Duration</TableHead>
            <TableHead scope="col">Hand</TableHead>
            <TableHead scope="col">Object</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>{e.segments.map(row)}</TableBody>
      </Table>
    </div>
  );
}

/* Recording contents --------------------------------------------------------- */

function RecordingContents() {
  return (
    <div>
      <SectionTitle title="What a full recording contains"
        note="The site replays robot joint positions only. Each original attempt is an HDF5 file with these groups, plus two camera videos." />
      <dl className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
        {RECORDING.map(([group, text]) => (
          <div key={group} className="flex gap-3 text-sm">
            <dt className="w-20 shrink-0 font-mono text-xs leading-5">{group}</dt>
            <dd className="text-muted-foreground">{text}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-6 max-w-3xl text-xs leading-relaxed text-muted-foreground">
        Phases and outcomes come from a heuristic labeler that uses only the recorded contacts and object
        motion. Its thresholds are hand-chosen and have not yet been checked against human labels.
      </p>
    </div>
  );
}
