import type { ReactNode } from "react";

export default function ComingSoon({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="band coming-soon">
      <p className="eyebrow">Coming soon</p>
      <h1>{title}</h1>
      {children}
    </section>
  );
}
