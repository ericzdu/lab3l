import { ArrowRight, ArrowUpRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

const base = import.meta.env.BASE_URL;

const WORKFLOW = [
  { title: "Capture", text: "Egocentric hand tracking from Apple Vision Pro." },
  { title: "Retarget", text: "Hand motion mapped to robot joints." },
  { title: "Simulate", text: "Robot arms act it out in MuJoCo." },
  { title: "Label", text: "Each demonstration saved as a labeled example." },
];

const TEAM = ["Eric Du", "Aadya Ganjigunta", "Helena Huang", "Kyle Ehrenreich", "Nick Tiesi", "Emma Zhang"];

function Section({ title, children, className }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <section className="border-t">
      <div className={`mx-auto max-w-6xl px-6 py-14 ${className ?? ""}`}>
        <h2 className="mb-6 text-2xl font-semibold tracking-tight">{title}</h2>
        {children}
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-10 px-6 py-16 md:grid-cols-[5fr_6fr]">
        <div>
          <Badge variant="secondary" className="mb-4 font-mono">Holos Team 1</Badge>
          <h1 className="text-4xl font-semibold tracking-tight text-balance md:text-5xl">
            Teleoperating robot hands with Apple Vision Pro
          </h1>
          <p className="mt-4 text-lg leading-relaxed text-muted-foreground">
            Our project, lab3l, matches real-time demonstrations to robot arm simulation using egocentric video
            captures. The recorded demonstrations will be labeled as examples for training robot manipulation
            policies.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Button asChild size="lg">
              <a href="#/demo">Try it in your browser <ArrowRight /></a>
            </Button>
            <Button asChild size="lg" variant="outline">
              <a href="https://github.com/ericzdu/lab3l">Source on GitHub <ArrowUpRight /></a>
            </Button>
          </div>
        </div>
        <figure>
          <img className="w-full rounded-xl border shadow-sm" src={`${base}img/hero.jpg`} alt="Two simulated Shadow Hands above a table with an apple, a plate, a block and a tray, seen from the operator's point of view." />
          <figcaption className="mt-2 text-xs text-muted-foreground">The operator's view of the set_the_table task in simulation.</figcaption>
        </figure>
      </section>

      <Section title="Workflow">
        <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {WORKFLOW.map((step, i) => (
            <li key={step.title}>
              <Card className="h-full gap-2">
                <CardHeader>
                  <span className="font-mono text-xs text-muted-foreground">0{i + 1}</span>
                  <CardTitle>{step.title}</CardTitle>
                  <CardDescription>{step.text}</CardDescription>
                </CardHeader>
              </Card>
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Team">
        <ul className="flex flex-wrap gap-2">
          {TEAM.map((name) => (
            <li key={name}>
              <Badge variant="outline" className="px-3 py-1 text-sm font-normal">{name}</Badge>
            </li>
          ))}
        </ul>
      </Section>
    </>
  );
}
