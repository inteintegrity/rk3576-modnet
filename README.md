# MODNet Background Removal on reComputer RK3576

Video portrait matting on the **real RK3576 NPU**, with an English FastAPI WebUI.
Reuse the official photographic checkpoint and original test video from
[sommo-io/modnet](https://github.com/sommo-io/modnet), without training.

Upload an MP4, select white background removal or upload a replacement image,
preview both videos, and download H.264/AAC MP4 plus measured timings. Every
source frame is processed; playback FPS is preserved.

## Run

On the RK3576 with Docker and a compatible RKNPU driver:

```bash
git clone https://github.com/inteintegrity/rk3576-modnet.git
cd rk3576-modnet
bash run_board.sh
```

Open `http://<board-ip>:8094`. Set `MODNET_PORT=8095` on first creation to change
ports. The original board demo is at `http://192.168.3.120:8094` on its LAN.

```bash
docker logs --tail 30 rk3576-modnet-service
docker stop rk3576-modnet-service
docker start rk3576-modnet-service
```

One worker owns one NPU context, switching models between jobs. The container
maps `/dev/dri` with default Docker isolation. No privileged mode or device-tree
mount is required. Uploads and outputs stay local. This is a LAN demo without
authentication or automatic file retention.

Tested: Armbian 26.11.3 / Ubuntu 26.04 aarch64, kernel
`6.1.172-vendor-rk35xx`, Debian 12 / Python 3.11 container, RKNN Toolkit2 and
Runtime 2.5.0, driver 0.9.8. Host Python 3.14 is unchanged. The pinned Seeed base
is specified in `Dockerfile`; its entrypoint is overridden. The deployed image
was assembled from that base and the documented dependencies. A fresh
Dockerfile build has not been independently rerun.

## Speed and detail

Real HTTP upload/process/download measurements from 2026-12-02:

| Profile | NPU input | NPU FPS | End-to-end FPS |
|---|---|---:|---:|
| Fine detail | 896x512 | 3.53 | 3.15 |
| **Balanced (default)** | 640x384 | **6.63** | **5.56** |
| Fast | 448x256 | 14.44 | 10.19 |

Every downloaded output was decoded and verified to contain all 122 original
frames at 1280x720 and 23.976 FPS. Fast is about 3.5x the original 2.88 FPS
end-to-end pipeline, at the cost of fine hair detail. It is below real time for
this source. Profile switching, busy HTTP 409, invalid profiles and ranged
video previews were also checked.

![Original, Fine detail, Balanced and Fast](docs/hair-comparison.jpg)

Left to right: original / Fine detail / Balanced / Fast, at source pixel scale.
Measured evidence is consolidated in [docs/benchmarks.json](docs/benchmarks.json).

The same high-resolution model took 284.65 ms through Python ctypes and
283.57 ms in native C++, with identical output. The approximately 0.4% change
was not a material speedup; most time is already inside RKNN. OpenCV soft-alpha
composition reduced a measured 720p blend from 35.57 ms to 4.25 ms, with 8-bit
pixel differences at most 1. Production retains the C API backend.

## Final files

```text
server.py, web/          FastAPI jobs and English interface
modnet_engine.py         Video processing and H.264/AAC encoding
rknn_backend.py          Checked binding to the actual RKNN C API
models/                 Three final RKNN models and provenance JSON
                        One official checkpoint for re-export
upstream/src/           Original MODNet architecture
upstream/assets/        Original MP4 and background example
cpp/benchmark.cpp       Optional C++ benchmark source
tools/                  Conversion, verification and packaging scripts
docs/                   One benchmark report and one comparison image
```

Generated ONNX, tensors, logs, binaries and output videos are excluded from
Git and release packaging. The official checkpoint is a source input to
conversion and is intentionally retained. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Re-export and convert

The included RKNN files run directly. To reproduce conversion, use a compatible
PyTorch / ONNX environment, or `/opt/convert/bin/python` in the container:

```bash
python tools/export_onnx.py --height 512 --width 896
python tools/export_onnx.py --height 384 --width 640 --output-dir models/balanced
python tools/export_onnx.py --height 256 --width 448 --output-dir models/fast
```

Each export strictly loads the official checkpoint, exports opset 11 and checks
sample frames 0, 60 and 120 against PyTorch. It generates ONNX, reference tensors,
sample inputs and export provenance locally; generated artifacts stay ignored.
Compile using Linux RKNN Toolkit2 2.5.0 (installed by the supplied Dockerfile):

```bash
python tools/convert_rknn.py
python tools/convert_rknn.py --onnx balanced/modnet.onnx --output balanced/modnet_rk3576_fp16.rknn
python tools/convert_rknn.py --onnx fast/modnet.onnx --output fast/modnet_rk3576_fp16.rknn
# After generating reference tensors with the exports above:
python tools/validate_npu.py
python tools/validate_npu.py --model fast/modnet_rk3576_fp16.rknn --reference-dir models/fast
```

The converter selects RK3576, embeds `(RGB - 127.5) / 127.5`, disables INT8
quantization and records hashes. Runtime input is **uint8 RGB NHWC**; do not
normalize twice. The backend checks tensor shapes and API return codes, then
copies output before releasing SDK buffers. There is no CPU or simulated
inference fallback.

For standalone conversion, use `requirements-convert.txt` and the official
[Toolkit2 wheel](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/packages/arm64)
for your Python and architecture. If GUI OpenCV needs missing libGL, replace it:

```bash
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
```

## CLI and verification

Use `/opt/convert/bin/python` inside the deployed container:

```bash
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/removed.mp4
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/replaced.mp4 \
  --background upstream/assets/background/background.jpg
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/fast.mp4 \
  --model models/fast/modnet_rk3576_fp16.rknn
python tools/test_api.py --profiles balanced fast quality --single-mode-per-profile
```

CLI defaults to Fine detail; WebUI and `POST /api/jobs` default to Balanced.
The API accepts `profile=balanced|fast|quality`. Avoid concurrent CLI and WebUI
inference while benchmarking.

NPU FPS times blocking `inputs_set/run/outputs_get/release` and output copy,
excluding warm-up. End-to-end FPS includes warm-up, decoding, resizing, blending,
encoding and audio mux. Upload and model loading/switching are excluded.
Playback FPS is independent of processing throughput.

For optional benchmark reproduction, generate ONNX files first:

```bash
python tools/benchmark_profiles.py
# Compile on the board, then execute inside the compatible container:
g++ -O3 -std=c++17 -Ivendor cpp/benchmark.cpp -ldl -o cpp/benchmark
python tools/benchmark_optimization.py
```

`tools/environment.py` records versions locally. `tools/build_release.py`
packages only Git-tracked final files and adds a SHA256 manifest. Verification
outputs remain under ignored paths.

## Quality and compatibility limits

Soft alpha is upsampled and composited directly, without hard thresholding,
erosion, mask reuse or frame skipping. H.264 MP4 here has no transparency:
removal produces white; replacement composites the selected image. Fixed model
input and background image resizing can distort other aspect ratios. Output
keeps source dimensions, padding odd H.264 dimensions by at most one pixel.
Optional audio is encoded AAC.

Original-model whole-image alpha MAE against ONNX was about 0.005-0.008.
Fractional-alpha pixels had larger errors, reaching about 0.128 MAE in the
original comparison; optional `--strict-edges` threshold 0.08 can fail. Fast
further changes fine edges. These comparisons measure conversion fidelity,
not accuracy against labeled truth. Halos, spill and difficult hair mixtures
remain. There is no retraining or temporal smoothing.

All 16 normalization and 9 resize operators compiled for NPU. An equivalent
normalization rewrite was re-fused; CPU normalization did not improve fidelity
and slowed inference to about 0.55 FPS. Neither experiment is in the final
pipeline. Remaining FP16 drift is unresolved. The vendor per-operation profiler
crashed with this runtime combination and is disabled in production.

Limits: MP4 256 MB, image 32 MB, video 3840x2160 / 240 FPS. Original preview
support depends on the uploaded codec; output is H.264/AAC. The short sample
does not establish general portrait quality.
