"""Stream the synthetic production workload against an existing, idle local endpoint."""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
import uuid

SEGMENT = ''.join(f'Record {i:04d}: alpha=17; beta=29; gamma=43. Keep all records unchanged.\n'
                  for i in range(192)) + '\nList integers starting at 1, separated by commas. Continue until the output limit; no explanation.'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def body(copies, model):
    return dict(model=model, temperature=0, seed=42, max_tokens=128, min_tokens=128,
                ignore_eos=True, stream=True, stream_options={'include_usage': True},
                chat_template_kwargs={'enable_thinking': False}, cache_salt=uuid.uuid4().hex,
                messages=[{'role':'user','content':SEGMENT*copies}])

def counters(base):
    with OPENER.open(base+'/metrics', timeout=10) as f:
        lines = f.read().decode().splitlines()
    values = []
    for name in ('request_prefill_time_seconds_sum','request_prefill_time_seconds_count',
                 'request_success_total','num_preemptions_total'):
        vals = [float(l.split()[-1]) for l in lines if l.startswith('vllm:'+name+'{') or l.startswith('vllm:'+name+' ')]
        if not vals:
            raise ValueError('Missing metric: '+name)
        values.append(sum(vals))
    return values

def run(base, payload):
    before = counters(base)
    req = urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),
                                 headers={'Content-Type':'application/json'})
    start = time.perf_counter()
    stamps, chunks, usage = [], [], None
    with OPENER.open(req,timeout=180) as f:
        for line in f:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if event.get('error'):
                raise ValueError('Server reported a stream error')
            usage = event.get('usage') or usage
            for choice in event.get('choices',[]):
                s = choice['delta'].get('content')
                if s:
                    stamps.append(time.perf_counter())
                    chunks.append(s)
    after = counters(base)
    prefill, count, success, preempt = (b-a for a,b in zip(before,after))
    if (count, success, preempt) != (1,1,0) or prefill <= 0:
        raise ValueError('Concurrent traffic, preemption or invalid counters')
    if not usage or usage['completion_tokens'] != 128 or len(stamps)<2:
        raise ValueError('Expected 128 generated tokens and a streaming endpoint')
    n = usage['prompt_tokens']
    return dict(tokens=n,ttft=stamps[0]-start,decode=127/(stamps[-1]-stamps[0]),
                input_tps=n/prefill,sha256=hashlib.sha256(''.join(chunks).encode()).hexdigest())

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=18011)
    parser.add_argument('--model',default='Qwen3.8-Flash-Next')
    args=parser.parse_args()
    base=f'http://127.0.0.1:{args.port}'
    rows={3:[],6:[]}
    for i in (-1,0,1,2):
        for copies in ((6,3) if i==1 else (3,6)):
            row=run(base,body(copies,args.model))
            print(json.dumps(dict(window=i,**row)),flush=True)
            rows[copies].append(row)
    for copies,group in rows.items():
        if len({(r['tokens'],r['sha256']) for r in group}) != 1:
            raise ValueError('Unstable token count or output')
        print(json.dumps(dict(tokens=group[0]['tokens'],**{
            key:statistics.median(r[key] for r in group[1:]) for key in ('ttft','input_tps','decode')})))
