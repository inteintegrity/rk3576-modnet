"""Measure resolution tradeoffs on real frames and complete original video."""
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modnet_engine import Matting,process
dest=ROOT/'outputs/optimization';dest.mkdir(parents=True,exist_ok=True)
profiles={'quality':ROOT/'models','balanced':ROOT/'models/balanced','fast':ROOT/'models/fast'}
cap=cv2.VideoCapture(str(ROOT/'upstream/assets/sample_video/sample.mp4'))
frames=[]
for index in [0,60,120]:
    cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read();assert ok
    frames.append((index,bgr))
cap.release()
images={i:[frame] for i,frame in frames}
report={};baseline={}
for name,path in profiles.items():
    engine=Matting(path/'modnet_rk3576_fp16.rknn')
    sess=ort.InferenceSession(str(path/'modnet.onnx'),providers=['CPUExecutionProvider'])
    try:
        metrics=[]
        for index,bgr in frames:
            rgb=cv2.cvtColor(cv2.resize(bgr,(engine.width,engine.height),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            x=np.ascontiguousarray((rgb.astype(np.float32)/127.5-1).transpose(2,0,1)[None])
            ref=sess.run(None,{'rgb':x})[0].squeeze()
            times=[]
            for _ in range(2):engine.runtime.infer_rgb(rgb)
            for _ in range(5):
                t=time.perf_counter();y=engine.runtime.infer_rgb(rgb);times.append(time.perf_counter()-t)
            assert np.isfinite(y).all() and y.shape==ref.shape
            err=np.abs(y-ref);edge=(ref>.05)&(ref<.95)
            alpha=cv2.resize(np.clip(y,0,1),(bgr.shape[1],bgr.shape[0]))
            if name=='quality':baseline[index]=alpha
            base_edge=(baseline[index]>.05)&(baseline[index]<.95)
            delta=np.abs(alpha-baseline[index])
            metrics.append({'frame':index,'npu_fps':1/float(np.mean(times)),
                            'matching_onnx_mae':float(err.mean()),'matching_onnx_edge_mae':float(err[edge].mean()),
                            'quality_npu_mae':float(delta.mean()),'quality_npu_edge_mae':float(delta[base_edge].mean())})
            bg=cv2.resize(cv2.imread(str(ROOT/'upstream/assets/background/background.jpg')),(bgr.shape[1],bgr.shape[0]))
            comp=cv2.blendLinear(bgr,bg,alpha,1-alpha)
            cv2.putText(comp,f'{name}: {engine.width}x{engine.height}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            images[index].append(comp)
            cv2.imwrite(str(dest/f'{name}-{index}.png'),comp)
            np.save(dest/f'{name}-{index}-alpha.npy',alpha)
        video=process(engine,ROOT/'upstream/assets/sample_video/sample.mp4',dest/f'{name}.mp4',ROOT/'upstream/assets/background/background.jpg')
        report[name]={'model_shape':engine.shape,'frames':metrics,'video':video}
        print(json.dumps({name:report[name]}),flush=True)
    finally:engine.close()
for index,row in images.items():
    # Head/hair crop shown at native source pixels for fair visual inspection.
    crop=[im[0:560,180:900] for im in row]
    cv2.imwrite(str(dest/f'hair-comparison-{index}.jpg'),np.concatenate(crop,axis=1))
(dest/'profiles.json').write_text(json.dumps(report,indent=2))
