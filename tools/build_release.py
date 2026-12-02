"""Package Git-tracked final files only, with a SHA256 manifest."""
import hashlib
import json
from pathlib import Path
import zipfile
import argparse
import subprocess
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=root/'dist/rk3576-modnet-release.zip')
a=p.parse_args()
names=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode('utf-8').split('\0')
files=[root/name for name in names if name and name!='release-manifest.json' and (root/name).is_file()]
if not files:raise RuntimeError('No tracked project files. Build from a Git checkout.')
manifest={'files':[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,
                    'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
dest=a.output.resolve()
dest.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for path in files:z.write(path,arcname='rk3576-modnet/'+path.relative_to(root).as_posix())
    z.writestr('rk3576-modnet/release-manifest.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
print(json.dumps({'archive':str(dest),'bytes':dest.stat().st_size,'files':len(files)+1,
                  'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()},indent=2))
