# Infra RSI Live

Explore how an infrastructure optimization run evolved. Replay experiments, inspect rejected candidates, and track the configuration the project retained. The dashboard runs in a browser with no build step, external assets, or framework dependencies.

## Quick start

Open [index.html](index.html) in a modern browser. **Runs** switches between a build pipeline and three simulated inference workloads. **Replay** advances one event at a time. Use **中文** or append `#zh` for Chinese. Project content stays in its original language.

Choose **Connect → Import JSON** to open [examples/build.json](examples/build.json). **Export snapshot** downloads the complete source snapshot, including other runs and fields the UI does not display. Remove private data before sharing.

## Connect a project

Any language can publish a UTF-8 JSON snapshot. Start with [the example](examples/build.json), give each run a stable ID and replace the sample stages, metrics and events. Set `simulated` to false for real measurements.

**Local file.** From this directory, run the optional helper with Node.js 20 or later. It reads the selected file on every request.

```sh
node serve.mjs examples/build.json
```

Open [the live view](http://127.0.0.1:8765/?source=/snapshot.json). The helper listens on loopback and serves only the dashboard assets and the selected snapshot. Set `PORT` to change the port. Stop it with Ctrl+C.

**Existing web service.** Copy `index.html`, `dashboard.js`, `protocol.js` and `demo.js` into the same static directory. Serve the snapshot from a same-origin GET route. Open `index.html?source=/api/rsi#en` or enter the route in **Connect**. Requests omit credentials and reject redirects. Keep API tokens and sensitive logs out of the URL and snapshot. Use a local adapter for private upstreams.

**Live updates.** Append events in your producer and replace the complete file atomically. The dashboard polls three seconds after each request, pauses while replaying or viewing a dialog, and retains the previous view on failure. **Live** means the endpoint responded successfully. The run status comes from the producer. The client loads the entire history in memory, so archive older runs for large deployments.

For example, this single-writer snippet adds a simulated measurement to a copy of the sample. Start the helper with `node serve.mjs current.json` and rerun the snippet to see new events arrive.

```python
import json
from pathlib import Path

path = Path("current.json")
source = path if path.exists() else Path("examples/build.json")
snapshot = json.loads(source.read_text(encoding="utf-8"))
events = snapshot["runs"][0]["events"]
events.append({
    "elapsed": events[-1]["elapsed"] + 240,
    "stage": 1,
    "title": "Repeat build",
    "decision": "accepted",
    "values": {"seconds": 240},
})
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(snapshot), encoding="utf-8")
temp.replace(path)
```

## Snapshot v1

The root object contains `version: 1`, a nonempty `runs` array and an optional boolean `simulated`. The browser validates the full snapshot before switching views. [protocol.js](protocol.js) contains the validator.

| Run field    | Meaning                                                                                                                                                                                            |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`, `name` | Unique string ID and display name. Optional `context` describes the environment.                                                                                                                   |
| `status`     | `running`, `paused`, `blocked`, `failed` or `completed`.                                                                                                                                           |
| `stages`     | Ordered array of stage names.                                                                                                                                                                      |
| `metrics`    | One or more objects with a unique `key`, display `label`, string `unit` and `goal` of `min` or `max`. Keys begin with an ASCII letter and allow letters, digits, underscores, periods and hyphens. |
| `events`     | One or more events in chronological order. Keep the metric keys and their meaning stable within a run.                                                                                             |

Each event has a `title`, zero-based `stage` index and nondecreasing `elapsed` seconds since the run started. Optional `agent` and `detail` are plain text. Progress events omit both `decision` and `values`.

| Measurement decision | Effect                                                                            |
| -------------------- | --------------------------------------------------------------------------------- |
| `baseline`           | First measurement. Supply every metric in `values`.                               |
| `accepted`           | Replace the supplied values, keeping other metrics unchanged.                     |
| `rejected`           | Record the candidate for inspection. Keep all previous measurements on the chart. |

Supply finite numbers keyed by metric. Each candidate needs at least one measurement. Your project owns acceptance decisions, correctness checks and comparisons at matched load. Start a new run for a new baseline.

Cards show relative improvement from baseline. Trial rows compare against the previous retained configuration. For `max`, improvement is `100 × (value − reference) / abs(reference)`. For `min`, reverse the sign. A positive percentage always means improvement. A zero reference has no relative percentage. Choose the raw metric from the chart menu to see its values.

## License

Apache-2.0 under the repository license. Include the repository LICENSE when redistributing this directory.
