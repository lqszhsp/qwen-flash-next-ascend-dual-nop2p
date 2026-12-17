"""Plan a new instance; do not replace, rename or stop existing services."""
import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
image = json.loads((HERE/'image.json').read_text())['production']
serve = json.loads((HERE/'serve.json').read_text())
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, type=Path)
parser.add_argument('--state', required=True, type=Path)
parser.add_argument('--start', action='store_true', help='Actually start containers; default prints a plan')
opt = parser.parse_args()
model, state = opt.model.resolve(), opt.state.resolve()
if any(':' in str(p) or '\n' in str(p) for p in (state, model)):
    raise SystemExit('Unsupported paths')
if model == state or model in state.parents or state in model.parents:
    raise SystemExit('Use separate model and state directories')
job = 'static51-' + uuid.uuid4().hex
common = ['docker','run','-d','--pull','never','--ulimit','memlock=-1:-1','-v',f'{model}:/model:ro']
ple = common + ['--name','static51-ple','--cap-add','IPC_LOCK','--memory','54g','--memory-swap','54g',
                '-v',f'{state}/ple:/state','--entrypoint','/opt/qwen38-venv/bin/python', image,
                '/opt/lock_ple_pages.py','--model','/model','--ready','/state/ple-ready.json']
worker = common + ['--name','static51-tp2','--network','host','--ipc','host','--privileged',
                   '--memory','134g','--memory-swap','134g','--env-file',str(HERE/'worker.env'),
                   '-e','HCCL_HOST_STAGED_JOB_ID='+job,'-v',f'{state}/cache:/root/.cache/vllm']
for p in ['/usr/local/Ascend/driver','/usr/local/sbin/npu-smi','/usr/local/dcmi']:
    worker += ['-v',f'{p}:{p}:ro']
worker += [image,*serve]
if not opt.start:
    print(shlex.join(ple))
    print(shlex.join(worker))
    raise SystemExit(0)
if not __debug__ or state.exists() or not (model/'config.json').is_file():
    raise SystemExit('Need a fresh state path and an existing checkpoint; run without -O')
subprocess.run(['docker','image','inspect',image],check=True,stdout=subprocess.DEVNULL)
with socket.socket() as s:
    s.bind(('127.0.0.1',18011))
for name in ('static51-ple','static51-tp2'):
    if not subprocess.run(['docker','container','inspect',name],capture_output=True).returncode:
        raise SystemExit('Container already exists: '+name)
subprocess.run([sys.executable,str(HERE/'verify_scales.py'),str(model)],check=True)
state.mkdir(mode=0o700,parents=True)
for sub in ['cache','ple']:
    (state/sub).mkdir()
owned = []
try:
    owned.append(subprocess.check_output(ple,text=True).strip())
    for _ in range(240):
        if (state/'ple/ple-ready.json').is_file():
            break
        if subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',owned[0]],text=True).strip()!='true':
            raise RuntimeError('PLE exited')
        time.sleep(2)
    else:
        raise TimeoutError('PLE readiness')
    owned.append(subprocess.check_output(worker,text=True).strip())
    for _ in range(360):
        if subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',owned[1]],text=True).strip()!='true':
            raise RuntimeError('Worker exited')
        if subprocess.run(['curl','--noproxy','*','--max-time','3','-fsS','http://127.0.0.1:18011/health'],capture_output=True).returncode==0:
            print('Ready on http://127.0.0.1:18011')
            break
        time.sleep(2)
    else:
        raise TimeoutError('Worker readiness')
except BaseException:
    for cid in reversed(owned):
        subprocess.run(['docker','stop','-t','30',cid],check=False)
    raise
