import sys, os, json, textwrap, subprocess, datetime
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

os.chdir(Path(__file__).resolve().parent)
font = os.environ.get('MONO_FONT','consola.ttf')
bold = os.environ.get('MONO_BOLD','consolab.ttf')
out = subprocess.check_output([sys.executable,'verify.py'],text=True).splitlines()
white, teal, blue, gray, gold = '#e4edf8','#6bf1ca','#8ecaff','#afc1d8','#ffcf83'
def render(name, title, rows):
    width=2560
    rows=[('MiniMax-M3-MXFP8   /   Ascend 950DT x 8   /   TP8',blue,40),
          (title,white,64),('',gray,20)]+rows
    height=100+sum(size+22 for _,_,size in rows)
    im=Image.new('RGB',(width,height),'#0b1321')
    draw=ImageDraw.Draw(im)
    y=50
    for s,c,size in rows:
        if not s:
            draw.line((72,y+8,width-72,y+8),fill='#334760',width=3)
        else:
            f=ImageFont.truetype(font if c in (gray,white) and size<60 else bold,size)
            x0,y0,x1,y1=draw.textbbox((76,y),s,font=f)
            assert x0>50 and x1<width-50 and y1<height-30 and y1<=y+size+20,(s,x1)
            draw.text((76,y),s,font=f,fill=c)
        y+=size+22
    im.save(name+'.png')
    print(name,im.size)
rule=('',gray,18)
render('accuracy','GSM8K  /  Independent test pass',[
    ('RECOMPUTED   verify.py   /   saved per-example scores',blue,42),
    (out[0],teal,76),(out[1],white,60),(out[2],gray,48),rule,
    ('EXCERPT   graph-full.log   /   sgl-eval 0.1.3',blue,42),
    *[(s,gold if 'warn' in s else white,52) for s in Path('gsm8k.log').read_text().splitlines()[:6] if s],
    rule,('Rendered from saved logs and scores. No partial retries included.',gray,46)])
render('performance','Streaming throughput and latency',[
    (out[-2],teal,56),
    ('In / Out in tokens   |   Rates in tok/s   |   Latencies in ms',gray,45),
    ('TTFT, TPOT, ITL are means. P99-F = TTFT p99. P99-P = TPOT p99.',gray,44),
    rule,*[(s,blue if i==0 else teal if i in (2,3,4) else white,52) for i,s in enumerate(out[3:-2])],
    rule,('Teal rows use repeats after compilation. N/A = one output token.',teal,44),
    ('P99 uses 4-64 requests per point. No paired baseline.',gold,44),
    ('Rendered from verify.py output recomputed from saved client timings.',gray,43)])
d=json.loads(Path('results/00.json').read_text())
def utc(t):
    return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).strftime('%H:%M:%S.%f')
logs=Path('server.log').read_text().splitlines()
ex=[next(s for s in logs if stamp in s) for stamp in ('10:07:21 TP0] Prefill','10:07:22 TP0] Decode')]
assert all(utc(d['wall'])[:8]<s[12:20]<utc(d['wall']+d['duration'])[:8] for s in ex)
render('logs','Point 00  /  Client and server excerpts',[
    ('CLIENT   run.log   /   results/00.json',blue,44),
    (f"UTC window   {utc(d['wall'])} - {utc(d['wall']+d['duration'])}   (derived)",gray,46),
    ('ID / input / output / concurrency / count / seconds / events per request',gray,44),
    (Path('run.log').read_text().splitlines()[0],white,54),
    ('Client output rate   '+out[4].split()[5]+' tok/s   (recomputed over the full window)',teal,46),
    rule,('SERVER   graph.log   /   same window, wrapped, process IDs removed',blue,44),
    *[(line,teal if '#cached-token' in line or 'graph: True' in line else white,47)
      for s in ex for line in textwrap.wrap(s,80,subsequent_indent='    ',break_on_hyphens=False)],
    rule,('Server throughput is sampled locally. Prefill runs eagerly.',gray,44),
    ('Rendered from saved logs. Time matching is at second resolution.',gray,44)])
