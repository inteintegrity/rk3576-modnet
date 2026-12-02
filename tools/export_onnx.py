"""Export unchanged upstream MODNet; verify real sample frames against PyTorch."""
import argparse
import hashlib
import json
import inspect
from pathlib import Path
import sys
import zipfile
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'upstream'))
from src.models.modnet import MODNet

class Matte(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(x, True)[2]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--width', type=int, default=896)
    p.add_argument('--output-dir',type=Path,default=ROOT/'models')
    a = p.parse_args()
    assert a.height % 32 == a.width % 32 == 0
    torch.set_num_threads(4)
    dest = a.output_dir.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    ckpt = ROOT / 'models/modnet_photographic_portrait_matting.ckpt'
    if not ckpt.exists():
        with zipfile.ZipFile(ROOT / 'upstream/modnet_weights.zip') as z:
            ckpt.write_bytes(z.read(ckpt.name))
    net = MODNet(backbone_pretrained=False)
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    net.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    model = Matte(net.eval()).eval()
    path = dest / 'modnet.onnx'
    extra={'dynamo':False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, torch.zeros(1, 3, a.height, a.width), str(path),
                      input_names=['rgb'], output_names=['alpha'], opset_version=11,
                      **extra)
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    cap = cv2.VideoCapture(str(ROOT / 'upstream/assets/sample_video/sample.mp4'))
    results = []
    for index in (0, 60, 120):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok: continue
        rgb = cv2.cvtColor(cv2.resize(frame, (a.width, a.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray((rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])
        with torch.no_grad(): y = model(torch.from_numpy(x)).numpy()
        out = session.run(None, {'rgb': x})[0]
        error = np.abs(out-y)
        results.append({'frame':index, 'mae':float(error.mean()), 'max_abs':float(error.max())})
        assert error.mean() < 1e-4 and error.max() < 0.005, results[-1]
        np.save(dest / f'reference_{index}.npy', out)
        cv2.imwrite(str(dest / f'input_{index}.png'), rgb[:,:,::-1])
    cap.release()
    report = {'input_shape':[1,3,a.height,a.width], 'output_shape':[1,1,a.height,a.width],
              'normalization':'RGB (value - 127.5) / 127.5', 'opset':11,
              'weights_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),
              'onnx_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'validation':results}
    (dest/'export.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
