"""Record actual userspace, model and runtime provenance."""
import ctypes
import hashlib
import importlib.metadata as meta
import json
from pathlib import Path
import platform

root=Path(__file__).resolve().parents[1]
class Version(ctypes.Structure):
    _fields_=[('api_version',ctypes.c_char*256),('drv_version',ctypes.c_char*256)]
report={'platform':platform.platform(),'python':platform.python_version(), 'packages':{}}
for name in ('rknn-toolkit2','rknn-toolkit-lite2','numpy','opencv-python-headless','onnx','onnxruntime','torch','fastapi','uvicorn','imageio-ffmpeg'):
    try: report['packages'][name]=meta.version(name)
    except meta.PackageNotFoundError: pass
path=Path('/usr/lib/librknnrt.so')
if path.exists(): report['runtime_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
# The SDK version query requires an initialized context, so versions are also
# captured verbatim by tools/validate_npu.py runtime initialization logs.
(root/'outputs').mkdir(exist_ok=True)
(root/'outputs/environment.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
