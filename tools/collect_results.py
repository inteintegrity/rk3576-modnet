"""Bundle measured board artifacts for the development host."""
from pathlib import Path
import collections
import json
import re
import tarfile
root=Path(__file__).resolve().parents[1]
text=(root/'conversion.log').read_text(errors='replace')
rows=re.findall(r'\]\s+\d+\s+(\w+)\s+(\w+)\s+(CPU|NPU)\s',text)
counts=collections.Counter((op,target) for op,dtype,target in rows)
report=[{'op':op,'target':target,'count':count} for (op,target),count in counts.items()]
(root/'outputs/compiled_targets.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
with tarfile.open(root/'results.tar.gz','w:gz') as tar:
    for name in ['models/modnet_rk3576_fp16.rknn','models/conversion.json']:
        tar.add(root/name,arcname=name)
    for path in (root/'outputs').iterdir():
        if path.is_file() and path.suffix in ('.json','.jpg','.mp4'):
            tar.add(path,arcname='outputs/'+path.name)
    for name in ['conversion.log','conversion-stable.log','conversion-cpu-norm.log',
                 'conversion-cpu-norm2.log','validation-final.log','validation-cpu-norm.log',
                 'validation-stable-all.log','profile-debug.log','api-test.log']:
        if (root/name).exists(): tar.add(root/name,arcname='outputs/'+name)
