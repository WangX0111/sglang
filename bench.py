import asyncio, json, random, sys, time
from pathlib import Path
import aiohttp

URL = "http://127.0.0.1:30000/generate"
POINTS = [(l,o,c) for l,o,cs in [
    (1024,1024,[1,8,16,32]), (16384,1024,[1,4,8,16]),
    (65536,1024,[1,4,8]), (65536,1,[1,2,4])] for c in cs]

async def run(idx, directory):
    l,o,c = POINTS[idx]
    n = max(4, 2*c)
    rng = random.Random(42+idx)
    def payload(i, size):
        ids = [1000 + idx*100+i] + [rng.randrange(4096,64000) for _ in range(l-1)]
        return json.dumps(dict(input_ids=ids,stream=True,
            sampling_params=dict(max_new_tokens=size,temperature=0,ignore_eos=True))).encode()
    warm = payload(0,min(o,32))
    data = [payload(i+1,o) for i in range(n)]
    sem = asyncio.Semaphore(c)
    async with aiohttp.ClientSession(headers={"Content-Type":"application/json"},
            timeout=aiohttp.ClientTimeout(total=600)) as session:
        async def request(body,size):
            async with sem:
                events = []
                start = time.perf_counter()
                async with session.post(URL,data=body) as res:
                    if res.status != 200:
                        raise RuntimeError(await res.text())
                    async for line in res.content:
                        now = time.perf_counter()
                        if not line.startswith(b"data:"):
                            continue
                        if line[5:].strip()==b"[DONE]":
                            break
                        m = json.loads(line[5:])["meta_info"]
                        k = m["completion_tokens"]
                        if k and (not events or events[-1][0]!=k):
                            events.append((k,now-start))
                assert m["prompt_tokens"]==l and m["cached_tokens"]==0 and k==size, m
                assert m["finish_reason"]["type"]=="length",m
                return dict(start=start,events=events,prompt=m["prompt_tokens"],
                    cached=m["cached_tokens"],output=k,finish=m["finish_reason"])
        w = await request(warm,min(o,32))
        wall = time.time()
        t = time.perf_counter()
        rows = await asyncio.gather(*(request(b,o) for b in data))
        duration = time.perf_counter()-t
        print(idx,l,o,c,n,duration,[len(r["events"]) for r in rows],flush=True)
        with (Path(directory)/f"{idx:02}.json").open("x") as f:
            json.dump(dict(index=idx,isl=l,osl=o,c=c,n=n,wall=wall,start=t,
                duration=duration,warmup=w,rows=rows),f)

for arg in sys.argv[2:] or range(len(POINTS)):
    asyncio.run(run(int(arg),sys.argv[1]))
