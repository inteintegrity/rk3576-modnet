"""Create a self-contained source/model/demo ZIP with SHA256 manifest."""
import hashlib
import json
from pathlib import Path
import zipfile
import argparse
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=root.parent/'rk3576-modnet-release.zip')
a=p.parse_args()
files=[]
for p in sorted(root.rglob('*')):
    if not p.is_file(): continue
    rel=p.relative_to(root)
    if any(x in {'.git','__pycache__','.venv','data'} for x in rel.parts): continue
    if p.name.endswith(('.tar.gz','.whl','.pyc')): continue
    if rel.as_posix() in {'release-manifest.json','models/modnet_stable.onnx'}: continue
    files.append(p)
manifest={'files':[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,
                    'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
path=root/'release-manifest.json'
path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
dest=a.output.resolve()
dest.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in files+[path]: z.write(p,arcname='rk3576-modnet/'+p.relative_to(root).as_posix())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
print(json.dumps({'archive':str(dest),'bytes':dest.stat().st_size,'files':len(files)+1,
                  'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()},indent=2))
