import ComingSoon from "./ComingSoon";

export default function Dataset() {
  return (
    <ComingSoon title="Dataset">
      <p className="lead">
        Statistics on the recorded demonstrations: episodes per task, success rates, recorded time, where
        failed attempts go wrong, and how many episodes pass our quality audit.
      </p>
      <p className="muted">We're gathering and auditing the team's recordings now. Check back soon.</p>
    </ComingSoon>
  );
}
