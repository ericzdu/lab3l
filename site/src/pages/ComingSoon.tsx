import type { ReactNode } from "react";
import { Badge } from "@/components/ui/badge";

export default function ComingSoon({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mx-auto min-h-[50vh] max-w-6xl px-6 py-16">
      <Badge variant="secondary" className="mb-4 font-mono">Coming soon</Badge>
      <h1 className="mb-4 text-4xl font-semibold tracking-tight">{title}</h1>
      <div className="max-w-2xl space-y-3 [&>p:first-child]:text-lg [&>p:first-child]:leading-relaxed">{children}</div>
    </section>
  );
}
