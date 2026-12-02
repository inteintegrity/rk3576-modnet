"""Compare RK3576 FP16 outputs to ONNX on unchanged real sample frames."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rknn_backend import RKNNRuntime

root = Path(__file__).resolve().parents[1]
import argparse
p=argparse.ArgumentParser()
p.add_argument('--model',default='modnet_rk3576_fp16.rknn')
p.add_argument('--reference-dir',type=Path,default=root/'models')
p.add_argument('--strict-edges',action='store_true',help='Fail if fractional-alpha MAE exceeds 0.08')
a=p.parse_args()
for index in (0,60,120):
    for name in (f'input_{index}.png',f'reference_{index}.npy'):
        if not (a.reference_dir/name).exists():
            p.error(f'Missing {a.reference_dir/name}. Run tools/export_onnx.py for this model shape first.')
r = RKNNRuntime(root/'models'/a.model)
try:
    records=[]
    tiles=[]
    for index in (0,60,120):
        bgr=cv2.imread(str(a.reference_dir/f'input_{index}.png'))
        x=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        for _ in range(2): r.infer_rgb(x)
        times=[]
        for _ in range(5):
            start=time.perf_counter()
            outputs=r.infer_rgb(x)
            times.append(time.perf_counter()-start)
        if outputs is None: raise RuntimeError('RKNN inference failed')
        y=outputs.reshape(bgr.shape[:2]).astype(np.float32)
        ref=np.load(a.reference_dir/f'reference_{index}.npy').squeeze()
        error=np.abs(y-ref)
        edge=(ref>0.05)&(ref<0.95)
        record={'frame':index,'mae':float(error.mean()),'max_abs':float(error.max()),
                'edge_mae':float(error[edge].mean()),'mean_inference_seconds':float(np.mean(times)),
                'npu_fps':1/float(np.mean(times)), 'alpha_min':float(y.min()),'alpha_max':float(y.max())}
        records.append(record)
        if not np.isfinite(y).all(): raise RuntimeError('Non-finite NPU alpha')
        alpha=np.clip(y,0,1)[:,:,None]
        replacement=cv2.resize(cv2.imread(str(root/'upstream/assets/background/background.jpg')), (bgr.shape[1],bgr.shape[0]))
        tiles.append(np.concatenate((bgr,np.repeat((alpha*255).astype(np.uint8),3,2),np.uint8(bgr*alpha+replacement*(1-alpha))),axis=1))
        np.save(root/f'models/npu_{index}.npy',y)
    dest=root/'outputs'
    dest.mkdir(exist_ok=True)
    cv2.imwrite(str(dest/'validation.jpg'),np.concatenate(tiles,axis=0))
    (dest/'npu_validation.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))
    assert all(x['mae']<0.02 for x in records), records
    if any(x['edge_mae']>=0.08 for x in records):
        print('WARNING: fractional-alpha MAE exceeds 0.08. See README accuracy limitations.')
        if a.strict_edges: raise RuntimeError('Strict edge fidelity check failed')
finally: r.close()
