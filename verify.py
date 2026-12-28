import json,sys,statistics as st,math
from pathlib import Path

def p99(values):
    x=sorted(values)
    i=(len(x)-1)*0.99
    return x[int(i)]+(x[math.ceil(i)]-x[int(i)])*(i-int(i))

def summarize(path):
    d=json.loads(path.read_text())
    n,l,o,c=d['n'],d['isl'],d['osl'],d['c']
    assert n==len(d['rows'])==max(4,2*c)
    ttft,tpot,itl=[],[],[]
    for i,row in enumerate([d['warmup']]+d['rows']):
        k=min(32,o) if i==0 else o
        assert (row['prompt'],row['output'],row['cached'])==(l,k,0)
        assert row['finish']['type']=='length'
        ids,times=zip(*row['events'])
        assert list(ids)==list(range(1,k+1)),(path,i,len(ids),k)
        assert list(times)==sorted(times) and times[0]>0
        if i==0:
            continue
        assert row['start']>=d['start'] and row['start']+times[-1]<=d['start']+d['duration']
        ttft.append(times[0]*1000)
        if k>1:
            tpot.append((times[-1]-times[0])*1000/(k-1))
            itl.extend((b-a)*1000 for a,b in zip(times,times[1:]))
    if itl:
        assert math.isclose(st.mean(itl),st.mean(tpot),abs_tol=1e-8)
    metrics=[l*n/d['duration'],o*n/d['duration'],st.mean(ttft),st.mean(tpot) if tpot else None,
             st.mean(itl) if itl else None,p99(ttft),p99(tpot) if tpot else None]
    return [l,o,c,f'{n}/{n}']+['N/A' if x is None else f'{x:.2f}' for x in metrics]


import os, re, hashlib
from collections import Counter
from datetime import datetime, timezone

if not __debug__:
    raise SystemExit("Run without -O to enable verification")
os.chdir(Path(__file__).resolve().parent)
if Path('SHA256SUMS').exists():
    for line in Path('SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ')
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name

m = json.loads(Path('metrics.json').read_text())
scores = list(map(json.loads, Path('scores.jsonl').read_text().splitlines()))
n = len(scores)
assert n == m['num_examples'] == 1319 and m['n_repeats'] == 1
assert {x['id'] for x in scores} == {f'custom-{i}' for i in range(n)}
counts = Counter((x['finish_reason'], x['symbolic_correct']) for x in scores)
assert counts == {('stop',True):1265, ('stop',False):36, ('length',False):18}
tokens = sum(x['num_generated_tokens'] for x in scores)
assert tokens == m['total_completion_tokens'] == 404867
assert math.isclose(tokens/m['latency_seconds'], m['output_throughput_tps'])
log = Path('gsm8k.log').read_text()
for key, value in dict(score=1265, stop_rate=1301, truncated_rate=18, error_rate=0).items():
    assert math.isclose(m['aggregate'][key], value/n)
    assert re.search(rf'\b{key}\s*=\s*{re.escape(format(value/n,".2%"))}', log)
print(f"GSM8K    1265 / {n} correct    {1265/n:.2%}")
print("36 incorrect at stop   18 truncated   0 service errors")
print(f"{tokens:,} completion tokens   |   1 independent pass")

server = Path('server.log').read_text().splitlines()
pre = [s for s in server if 'Prefill batch,' in s]
dec = [s for s in server if 'Decode batch,' in s]
assert len(pre)==1135 and all('#cached-token: 0,' in s for s in pre)
assert len(dec)==879 and all('npu graph: True' in s for s in dec)
def stamp(s):
    return datetime.fromisoformat(s[1:20]).replace(tzinfo=timezone.utc).timestamp()
jit = [(stamp(s),s.split()[5],float(s.split()[7])) for s in server if 'Triton kernel' in s]
assert len(jit)==149
grid = [(l,o,c) for l,o,cs in [(1024,1024,[1,8,16,32]),(16384,1024,[1,4,8,16]),
        (65536,1024,[1,4,8]),(65536,1,[1,2,4])] for c in cs]
def table(name):
    return [[v.strip() for v in s.strip('|').split('|')] for s in Path(name).read_text().splitlines()[2:]]
final, initial = table('table.md'), table('initial.md')
assert len(final)==len(initial)==14
repeat = [1,2,3]
total = 0
widths = [5,4,2,5,8,6,8,5,5,8,5]
def display(values):
    print('  '.join(str(v).rjust(w) for v,w in zip(values,widths)))
display('In Out C OK In/s Out/s TTFT TPOT ITL P99-F P99-P'.split())
for old,i in [(False,i) for i in range(14)]+[(True,i) for i in repeat]:

    folder = 'excluded' if old else 'results'
    path = Path(folder)/f'{i:02}.json'
    d = json.loads(path.read_text())
    assert d['index']==i and (d['isl'],d['osl'],d['c'])==grid[i]
    row = summarize(path)
    assert list(map(str,row))==(initial if old else final)[i],path
    if i not in repeat:
        assert initial[i]==final[i]
    client = 'repeat.log' if not old and i in repeat else 'run.log'
    line = ' '.join(str(d[k]) for k in ('index','isl','osl','c','n','duration'))
    assert line+' '+str([len(x['events']) for x in d['rows']]) in Path(client).read_text().splitlines()
    w = d['wall']
    hits = {(int(t-w),k) for t,k,sec in jit if t+1>=w and t-sec<w+d['duration']}
    expected = {1:[1,4,5],2:[1,33],3:[3]}[i] if old else []
    assert hits=={(offset,"'_row_argmax_kernel'") for offset in expected},path
    if not old:
        display(row)
        total += d['n']
assert total==220
print(f"14 points   {total}/{total} timed requests   0 cached tokens")
print(f"{len(pre)} zero-cache prefills   {len(dec)} graph decodes   3 first runs excluded")
