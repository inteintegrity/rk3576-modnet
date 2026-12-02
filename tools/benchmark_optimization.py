"""Real board measurements; does not enable vendor's unstable perf flag."""
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rknn_backend import RKNNRuntime,Input,Output

out=ROOT/'outputs/optimization'
out.mkdir(parents=True,exist_ok=True)
model=ROOT/'models/modnet_rk3576_fp16.rknn'
r=RKNNRuntime(model)
try:
    cap=cv2.VideoCapture(str(ROOT/'upstream/assets/sample_video/sample.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES,60)
    ok,frame=cap.read();cap.release()
    if not ok:raise RuntimeError('Cannot decode sample frame 60')
    rgb=cv2.cvtColor(cv2.resize(frame,(r.width,r.height),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    rgb.tofile(out/'input.rgb')
    for _ in range(3):r.infer_rgb(rgb)
    samples=[];stages=[]
    for _ in range(30):
        t=time.perf_counter(); start=t
        item=Input(0,rgb.ctypes.data,rgb.nbytes,0,3,1)
        r.check(r.lib.rknn_inputs_set(r.ctx,1,C.byref(item)),'input');now=time.perf_counter();row=[now-t];t=now
        r.check(r.lib.rknn_run(r.ctx,None),'run');now=time.perf_counter();row.append(now-t);t=now
        output=Output(1,0,0,None,0)
        r.check(r.lib.rknn_outputs_get(r.ctx,1,C.byref(output),None),'get');now=time.perf_counter();row.append(now-t);t=now
        try:y=np.ctypeslib.as_array(C.cast(output.buf,C.POINTER(C.c_float)),shape=(r.height,r.width)).copy()
        finally:
            now=time.perf_counter();row.append(now-t);t=now
            r.check(r.lib.rknn_outputs_release(r.ctx,1,C.byref(output)),'release')
        now=time.perf_counter();row.append(now-t)
        stages.append(row);samples.append(now-start)
    python={'mean_ms':1000*float(np.mean(samples)),'fps':1/float(np.mean(samples)),
            'stages_ms':(np.mean(stages,axis=0)*1000).tolist()}
finally:r.close()
raw=subprocess.check_output([str(ROOT/'cpp/benchmark'),str(model),str(out/'input.rgb'),str(out/'cpp-alpha.f32'),'30'],text=True)
cpp=json.loads(raw.strip().splitlines()[-1])
cpp_y=np.fromfile(out/'cpp-alpha.f32',dtype=np.float32).reshape(y.shape)
assert np.isfinite(cpp_y).all() and np.max(np.abs(cpp_y-y))<1e-6
cap=cv2.VideoCapture(str(ROOT/'upstream/assets/sample_video/sample.mp4'))
cap.set(cv2.CAP_PROP_POS_FRAMES,60);ok,frame=cap.read();cap.release();assert ok
alpha=cv2.resize(y,(frame.shape[1],frame.shape[0]));alpha=np.clip(alpha,0,1)
bg=cv2.resize(cv2.imread(str(ROOT/'upstream/assets/background/background.jpg')),(frame.shape[1],frame.shape[0]))
cpu={}
for method in ('numpy','opencv'):
    timings=[]
    for _ in range(25):
        t=time.perf_counter()
        if method=='numpy':blend=np.clip(frame.astype(np.float32)*alpha[:,:,None]+bg.astype(np.float32)*(1-alpha[:,:,None]),0,255).astype(np.uint8)
        else:blend=cv2.blendLinear(frame,bg,alpha,1-alpha)
        timings.append(time.perf_counter()-t)
    cpu[method+'_mean_ms']=1000*float(np.mean(timings[5:]))
    if method=='numpy':reference=blend
cpu['pixel_mae']=float(np.abs(reference.astype(float)-blend.astype(float)).mean())
cpu['pixel_max_abs']=int(np.max(np.abs(reference.astype(int)-blend.astype(int))))
report={'python':python,'cpp':cpp,'stage_names':['inputs_set','rknn_run','outputs_get','copy','release'],
        'cpp_python_output_max_abs':float(np.max(np.abs(cpp_y-y))),'blend':cpu,'opencv_threads':cv2.getNumThreads()}
(out/'language_and_blend.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
