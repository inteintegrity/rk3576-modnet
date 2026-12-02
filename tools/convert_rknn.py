"""Compile floating-point MODNet for RK3576. Run on Linux with RKNN Toolkit2."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time
import argparse
from rknn.api import RKNN

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--onnx',default='modnet.onnx')
p.add_argument('--output',default='modnet_rk3576_fp16.rknn')
p.add_argument('--cpu-norm',action='store_true')
a=p.parse_args()
targets=None
if a.cpu_norm:
    import onnx
    targets={n.name+'#1':'cpu' for n in onnx.load(str(root/'models'/a.onnx)).graph.node if n.op_type=='InstanceNormalization'}
r = RKNN(verbose=True)
t = time.perf_counter()
try:
    for stage, action in [
        ('config', lambda: r.config(target_platform='rk3576', mean_values=[[127.5]*3], std_values=[[127.5]*3], optimization_level=3,op_target=targets)),
        ('load', lambda: r.load_onnx(model=str(root/'models'/a.onnx))),
        ('build', lambda: r.build(do_quantization=False)),
        ('export', lambda: r.export_rknn(str(root/'models'/a.output)))]:
        code = action()
        if code != 0: raise RuntimeError(f'{stage} failed: {code}')
    report = {'target':'rk3576', 'quantization':False, 'toolkit2':importlib.metadata.version('rknn-toolkit2'),
              'seconds':time.perf_counter()-t}
    report['cpu_norm']=a.cpu_norm
    for name in (a.onnx,a.output):
        report[name+'_sha256'] = hashlib.sha256((root/'models'/name).read_bytes()).hexdigest()
    (root/'models'/Path(a.output).with_suffix('.json')).write_text(json.dumps(report, indent=2))
finally:
    r.release()
