# MiniMax-M3-MXFP8 on Ascend 950DT · SGLang PR #62455

Run `python verify.py` after extraction with standard Python 3.10+ and assertions enabled. This offline check reads the saved data, checks SHA256SUMS, reconstructs the accuracy breakdown, compares every performance cell with both recorded tables, matches client output and checks the server log flags and compilation windows. See [commands and environment](commands.md) for the two separate server launches and clients.

## GSM8K

One independent full test pass scored **1,265/1,319 (95.91%)**. Of the 54 misses, 36 stopped normally and 18 reached the token limit. There were zero service errors. This excludes an interrupted pass and a partial retry. No new evaluation was run to prepare this evidence.

[scores.jsonl](scores.jsonl) retains only the original example index, finish reason, symbolic grading flag and generated token count. The verifier aggregates those flags and compares them to [selected evaluator metrics](metrics.json) and the [graph-full.log excerpt](gsm8k.log). It cannot independently regrade removed answers. Original output JSONL SHA-256 was `83ba3da969275ce455ace019b61b010ebd3e61e41b9a9243c2f09eed640d10f2`.

Accuracy ran on an uncommitted snapshot of `9a3e407e2148804e11591bd18730619b3adb434b` with patch SHA-256 `5489cfcf99165cd9bed6469d973c184cd12ba722ac63ec76d282dd850444b698`. Speed ran on `0211373d7ece24a28c21275cd9bf0ef20c579a84`. The deployment audit found only two unit test files differed and matched all 8,393 Python tree files by hash. Both deployments matched the [four model metadata hashes](model.sha256). The 31 weight shards were counted only. Source trees and weights are outside this package.

![Recomputed accuracy and saved evaluator summary](accuracy.png)

## Streaming benchmark

[Selected results](table.md) cover 220/220 timed requests. [bench.py](bench.py) sends seeded random IDs to /generate with greedy sampling, streaming and EOS ignored. One warmup of up to 32 tokens precedes each point. Concurrency C caps in-flight requests. Each point measures max(4, 2C) requests, including drain. The JSON files in results/ retain the original client wall start, monotonic timestamps, warmup, request lengths and every cumulative token event in seconds. No prompts or token IDs are stored.

Throughput divides total input or output tokens by elapsed batch seconds. Latencies are milliseconds. TTFT measures request start to first event. TPOT divides first-to-last time by output length minus one. ITL pools successive event gaps. Equal output lengths make mean ITL and mean TPOT coincide. Both are undefined for one output token. P99 interpolates at 0.99 times (n − 1) in sorted request values. With 4–64 requests per point it describes this sample only. There was no paired baseline, so these measurements cannot establish a speedup.

![All selected points](performance.png)

## Run selection and log scope

[Initial table](initial.md) and [first client lines](run.log) include points 01–03 at 1,024 input and output tokens with C = 8, 16 and 32. Their timed windows overlapped logged Triton compilation of _row_argmax_kernel. The raw first attempts remain in excluded/. After one radix cache flush all three were repeated with the same seeded inputs. [Repeat lines](repeat.log) correspond to results/01.json through 03.json. No logged compilation overlapped the selected windows. The check uses the reported compile duration and a one-second timestamp allowance. Silent compilation cannot be ruled out.

[Server excerpts](server.log) retain all speed-server batch entries and compilation timing lines, with process IDs and warning boilerplate removed. The 1,135 zero-cache prefill entries and 879 graph-enabled decode entries include warmups and excluded runs. These counts refer to logged batches. Point 00 matches by UTC window to second resolution. Instantaneous server readings and whole-window client throughput use different intervals.

![Point 00 client and server excerpts](logs.png)

The PNGs were rendered after the runs. To regenerate them in a working copy, install Pillow and run `python render.py` with Consolas or set MONO_FONT and MONO_BOLD to compatible monospace font files. Different fonts or encoders may change the image hashes. Keep the original archive for verification.
