"""Overlay matching artifacts onto a local Seq45 base, without pulling a registry image."""
import argparse,hashlib,json,shutil,subprocess,tempfile
from pathlib import Path

here=Path(__file__).resolve().parent
info=json.loads((here/'image.json').read_text())
ap=argparse.ArgumentParser()
ap.add_argument('--artifacts',type=Path,required=True)
ap.add_argument('--build',action='store_true')
args=ap.parse_args()
with tempfile.TemporaryDirectory(prefix='static51-') as temp:
    root=Path(temp)
    recipe=['FROM '+info['base']]
    for i,(target,digest) in enumerate(info['overlay'].items()):
        name=Path(target).name
        src=(here.parent/'overlay' if name.endswith('.py') else args.artifacts)/name
        dst=root/f'item{i}'
        if not src.is_file():
            raise SystemExit('Supply matching local artifact: '+str(src))
        shutil.copyfile(src,dst)
        if hashlib.sha256(dst.read_bytes()).hexdigest()!=digest:
            raise SystemExit('Hash mismatch: '+name)
        recipe.append(f'COPY item{i} {target}')
    print('All nine overlay hashes verified')
    if args.build:
        subprocess.run(['docker','image','inspect',info['base']],check=True,stdout=subprocess.DEVNULL)
        result=subprocess.check_output(['docker','build','--network','none','--pull=false','-q','-f','-',str(root)],
                                       input='\n'.join(recipe)+'\n',text=True)
        print('Local candidate (not automatically trusted):',result.strip().splitlines()[-1])
