import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const input =
  process.argv[2] ||
  fileURLToPath(new URL("./examples/build.json", import.meta.url));
const port = Number(process.env.PORT || 8765);
const assets = new Map(
  ["/index.html", "/dashboard.js", "/protocol.js", "/demo.js"].map((path) => [
    path,
    new URL("." + path, import.meta.url),
  ]),
);
createServer(async (req, res) => {
  const path = req.url.split("?")[0];
  const live = path === "/snapshot.json";
  const file = live ? input : assets.get(path === "/" ? "/index.html" : path);
  if (!file || req.method !== "GET") {
    res.writeHead(404).end();
    return;
  }
  try {
    const data = await readFile(file);
    const type = live
      ? "application/json"
      : file.pathname.endsWith(".js")
        ? "text/javascript"
        : "text/html";
    res.writeHead(200, {
      "Content-Type": type + "; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    });
    res.end(data);
  } catch {
    res.writeHead(503).end("Snapshot or asset unavailable");
  }
}).listen(port, "127.0.0.1", () =>
  console.log(
    `Infra RSI Live  http://127.0.0.1:${port}/?source=/snapshot.json`,
  ),
);
