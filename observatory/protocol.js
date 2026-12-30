// The wire format uses plain JSON. State after each event is derived, never written back.
function parseSnapshot(input) {
  const check = (ok, path) => {
    if (!ok) throw Error(`Invalid snapshot: ${path}`);
  };
  const text = (v) => typeof v === "string" && v.trim();
  const list = (v) => Array.isArray(v) && v.length > 0;
  check(input?.version === 1, "version (expected 1)");
  check(
    input.simulated === undefined || typeof input.simulated === "boolean",
    "simulated",
  );
  check(list(input.runs), "runs");
  const ids = new Set();
  return input.runs.map((r, i) => {
    const path = `runs[${i}]`;
    check(text(r?.id) && !ids.has(r.id), path + ".id");
    ids.add(r.id);
    check(
      text(r.name) && (r.context === undefined || text(r.context)),
      path + ".name / context",
    );
    check(
      ["running", "completed", "blocked", "failed", "paused"].includes(
        r.status,
      ),
      path + ".status",
    );
    check(list(r.stages) && r.stages.every(text), path + ".stages");
    check(list(r.metrics), path + ".metrics");
    const keys = new Set();
    r.metrics.forEach((m, k) => {
      check(
        text(m?.key) &&
          /^[a-zA-Z][\w.-]*$/.test(m.key) &&
          !keys.has(m.key) &&
          text(m.label) &&
          typeof m.unit === "string" &&
          ["max", "min"].includes(m.goal),
        `${path}.metrics[${k}]`,
      );
      keys.add(m.key);
    });
    check(list(r.events), path + ".events");
    let current = null,
      trial = -1,
      last = -1;
    const frames = r.events.map((event, j) => {
      const at = `${path}.events[${j}]`;
      check(
        text(event?.title) &&
          Number.isFinite(event.elapsed) &&
          event.elapsed >= 0 &&
          event.elapsed >= last,
        at + ".title / elapsed",
      );
      last = event.elapsed;
      check(
        Number.isInteger(event.stage) &&
          event.stage >= 0 &&
          event.stage < r.stages.length,
        at + ".stage",
      );
      for (const field of ["agent", "detail"])
        check(
          event[field] === undefined || text(event[field]),
          at + "." + field,
        );
      const { decision, values } = event;
      const previous = current;
      if (decision !== undefined) {
        check(
          current
            ? ["accepted", "rejected"].includes(decision)
            : decision === "baseline",
          at + ".decision",
        );
        check(
          values &&
            typeof values === "object" &&
            !Array.isArray(values) &&
            Object.keys(values).length &&
            Object.entries(values).every(
              ([key, value]) => keys.has(key) && Number.isFinite(value),
            ),
          at + ".values",
        );
        if (!current)
          check(
            Object.keys(values).length === keys.size,
            at + ".values (all baseline metrics required)",
          );
        if (decision !== "rejected") current = { ...current, ...values };
        trial++;
      } else check(values === undefined, at + ".decision");
      return { ...event, index: j, current, previous, trial };
    });
    return { ...r, frames, baseline: frames.find((e) => e.current)?.current };
  });
}
function improvement(metric, value, start) {
  if (start === 0) return null;
  return (
    (((metric.goal === "min" ? -1 : 1) * (value - start)) / Math.abs(start)) *
    100
  );
}
