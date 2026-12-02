"""Real RKNN C API matting and streaming H.264 video composition."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
import cv2
import imageio_ffmpeg
import numpy as np
from rknn_backend import RKNNRuntime

ROOT = Path(__file__).resolve().parent
MODEL_PROFILES={
    'quality':ROOT/'models/modnet_rk3576_fp16.rknn',
    'balanced':ROOT/'models/balanced/modnet_rk3576_fp16.rknn',
    'fast':ROOT/'models/fast/modnet_rk3576_fp16.rknn',
}

class Matting:
    def __init__(self, model=ROOT/'models/modnet_rk3576_fp16.rknn'):
        self.runtime = RKNNRuntime(model)
        self.height,self.width=self.runtime.height,self.runtime.width
        self.shape=[1,3,self.height,self.width]
        self.model_path=Path(model)
        self.profile=next((name for name,path in MODEL_PROFILES.items() if path.resolve()==self.model_path.resolve()),'custom')

    def infer(self, bgr):
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.width,self.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        output = self.runtime.infer_rgb(rgb)
        elapsed = time.perf_counter()-start
        alpha = output.reshape(self.height,self.width)
        if not np.isfinite(alpha).all(): raise RuntimeError('Non-finite NPU output')
        alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        np.clip(alpha,0,1,out=alpha)
        return alpha[:,:,None], elapsed

    def close(self):
        self.runtime.close()

def process(engine, source, output, background=None, progress=None):
    """E2E timer includes decode, resize, NPU, blend, encoding and audio mux."""
    start=time.perf_counter()
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError('Cannot decode the uploaded MP4')
    fps=cap.get(cv2.CAP_PROP_FPS)
    width,height=int(cap.get(3)),int(cap.get(4))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0<fps<=240 or not 0<width<=3840 or not 0<height<=2160:
        cap.release()
        raise ValueError('Video must be at most 3840x2160, with a valid FPS up to 240')
    bg=cv2.imread(str(background)) if background else None
    if background and bg is None:
        cap.release()
        raise ValueError('Cannot decode the background image')
    bg=cv2.resize(bg,(width,height),interpolation=cv2.INTER_AREA) if bg is not None else np.full((height,width,3),255,np.uint8)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    frames=0
    npu_seconds=0.0
    latencies=[]
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error',
             '-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0',
             '-i',str(source),'-map','0:v:0','-map','1:a?',
             '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-preset','veryfast',
             '-crf','18','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(output)]
    try:
        # Warm-up is outside NPU frame statistics, inside the E2E timer.
        for _ in range(2): engine.infer(np.zeros((height,width,3),np.uint8))
        with tempfile.TemporaryFile() as log:
            encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    alpha,elapsed=engine.infer(frame)
                    weight=alpha[:,:,0]
                    composite=cv2.blendLinear(frame,bg,weight,1-weight)
                    encoder.stdin.write(composite.tobytes())
                    frames+=1
                    npu_seconds+=elapsed
                    latencies.append(elapsed)
                    if progress: progress(frames,total)
                encoder.stdin.close()
                if encoder.wait()!=0:
                    log.seek(0)
                    raise RuntimeError('FFmpeg failed: '+log.read().decode(errors='replace')[-2000:])
            except BaseException:
                if encoder.poll() is None: encoder.kill()
                encoder.wait()
                raise
        if frames==0: raise ValueError('Video contains no readable frames')
        seconds=time.perf_counter()-start
        result={'backend':'RKNN C API / RK3576 NPU','sdk':engine.runtime.version,'frames':frames,'source_fps':fps,
                'source_width':width,'source_height':height,'model_shape':engine.shape,
                'profile':engine.profile,
                'composition':'OpenCV blendLinear / soft alpha',
                'mode':'replace' if background else 'remove (white MP4 background)',
                'npu_inference_seconds':npu_seconds,'npu_fps':frames/npu_seconds,
                'npu_mean_ms':1000*npu_seconds/frames,'npu_p95_ms':1000*float(np.percentile(latencies,95)),
                'end_to_end_seconds':seconds,'end_to_end_fps':frames/seconds,
                'timing_note':'NPU FPS times blocking RKNN inputs_set/run/outputs_get/release calls including runtime overhead and output copy; E2E includes warmup, decode, composition, encode and mux, excludes upload and model loading.'}
        output.with_suffix('.json').write_text(json.dumps(result,indent=2))
        return result
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    finally: cap.release()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--background',type=Path)
    p.add_argument('--model',type=Path,default=ROOT/'models/modnet_rk3576_fp16.rknn')
    a=p.parse_args()
    engine=Matting(a.model)
    try: print(json.dumps(process(engine,a.source,a.output,a.background),indent=2))
    finally: engine.close()
