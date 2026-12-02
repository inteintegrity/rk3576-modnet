# MODNet Background Removal on reComputer RK3576

An English FastAPI video matting application using the **real RK3576 NPU**.
The photographic MODNet checkpoint and original test video are reused from
[sommo-io/modnet](https://github.com/sommo-io/modnet), without training.

## Run the deployed demo

Open **http://192.168.3.120:8094**. Upload an MP4 or use the original sample,
select white background removal or image replacement, then click **Process
video**. Both previews, measured FPS, a timing report and the MP4 download appear
when processing finishes. The service runs in `rk3576-modnet-service`, with a
Docker restart policy. The board project is `/home/seeed/rk3576-modnet`.

The WebUI now offers **Balanced (default, 640x384)**, **Fast (448x256)** and
**Fine detail (original 896x512)**. Smaller model inputs trade fine hair detail
for speed; output videos still contain every source frame at the original
resolution and playback rate. The NPU context is switched between profiles only
while holding the job lock, so only one model is active at a time.

```bash
# On the board, from the project directory:
bash run_board.sh
docker logs --tail 30 rk3576-modnet-service
docker stop rk3576-modnet-service
docker start rk3576-modnet-service
```

For a fresh board with the same NPU driver and Docker installed, copy the whole
project (including `models/`, `upstream/assets/`) and run `bash run_board.sh`.
It builds the pinned Dockerfile if the service container does not exist. The
Dockerfile's default command launches one Uvicorn worker. It mounts the source
at `/workspace` and maps `/dev/dri`, with default Docker isolation. No privileged
container, device-tree mount or host Python changes are required by the final
backend. To use a different port on first creation, set `MODNET_PORT=8095`.

The currently deployed image `rk3576-modnet:env` was assembled interactively from
the pinned Seeed base and the documented dependencies; the Dockerfile describes
the clean build path. A fresh Dockerfile build has not been independently rerun.

## Optimization measured on 2026-12-02

Same original 122-frame MP4, 1280x720, 23.976 FPS, real RK3576 FP16 inference.
These figures include the optimized soft-alpha composition step:

| Profile | Model input | NPU inference FPS | End-to-end FPS | Video processing time |
|---|---|---:|---:|---:|
| Fine detail | 896x512 | 3.54 | 3.17 | 38.43 s |
| Balanced | 640x384 | 6.64 | 5.73 | 21.31 s |
| Fast | 448x256 | 14.51 | 10.64 | 11.46 s |

These are sequential CLI measurements of background replacement, including
decode, warm-up, composition, H.264 encode and audio mux. API measurements and
model-switching checks are in `outputs/optimization/api_profiles_validation.json`.
The live HTTP tests measured 5.56 FPS for Balanced white removal, 10.19 FPS
for Fast replacement, and 3.15 FPS for Fine detail replacement. Each uploaded,
downloaded and fully decoded output contained all 122 frames, and ranged video
preview requests returned HTTP 206. All three profiles were switched in one
server process; invalid profiles and concurrent jobs were rejected as expected.
Fast is approximately 3.7x the original 2.88 FPS end-to-end baseline, but still
below the sample's real-time playback speed. No frames are skipped, masks are
not reused between frames, and there is no CPU or simulated inference fallback.

The same high-resolution model and RGB input were tested with 30 measured calls
after three warm-up calls in each language:

| Caller | Mean inference call | FPS |
|---|---:|---:|
| Python calling RKNN C API through ctypes | 284.65 ms | 3.513 |
| Native C++ calling the same RKNN C API | 283.57 ms | 3.526 |

Outputs were identical (maximum absolute difference 0). The approximately 0.4%
difference is not evidence of a material C++ speedup in this experiment. About
264 ms is already spent inside `rknn_run`, plus about 18 ms in `inputs_set`.
Changing the Python caller does not reduce the model's NPU workload. The C++
benchmark remains in `cpp/benchmark.cpp`; production retains the simpler
existing C API backend.

The measured 720p blend cost fell from 35.57 ms with temporary NumPy RGB float
arrays to 4.25 ms with `cv2.blendLinear`. Both use the same soft alpha; tested
8-bit pixel differences were at most 1 due to rounding/weight normalization.
Even Fine detail improves from the original 2.88 FPS to 3.17 FPS end to end
without changing model resolution.

The smaller models are exported from the same unchanged official photographic
weights, without training or INT8 quantization. Matching-ONNX whole-image alpha
MAE over sample frames 0, 60, 120 was approximately 0.0058–0.0078 for Balanced
and 0.0073–0.0098 for Fast. Fractional-alpha pixels have larger errors, and
resolution changes also change the underlying MODNet prediction. These metrics
are conversion comparisons, not accuracy against labeled truth. Hair comparison
images in `outputs/optimization/hair-comparison-*.jpg` show, left to right,
original / Fine detail / Balanced / Fast. Inspect Fast's coarser silhouette and
fine-hair loss before using it for a particular scene. All three full videos
and per-frame comparisons are retained in `outputs/optimization/`.

Reproduce the additional model exports on the PyTorch development machine:

```bash
python tools/export_onnx.py --height 384 --width 640 --output-dir models/balanced
python tools/export_onnx.py --height 256 --width 448 --output-dir models/fast
```

Compile on Linux in the existing Toolkit2 environment, then benchmark on an
idle board (pause WebUI processing during CLI benchmarks):

```bash
python tools/convert_rknn.py --onnx balanced/modnet.onnx --output balanced/modnet_rk3576_fp16.rknn
python tools/convert_rknn.py --onnx fast/modnet.onnx --output fast/modnet_rk3576_fp16.rknn
python tools/benchmark_profiles.py
# Build with board g++, using the container's compatible dynamic C++ library:
g++ -O3 -std=c++17 -Ivendor cpp/benchmark.cpp -ldl -o cpp/benchmark
# Run in the board container:
python tools/benchmark_optimization.py
python tools/test_api.py --profiles balanced fast quality --single-mode-per-profile
```

The first static-libstdc++ benchmark binary required GLIBC 2.38 and could not run
inside Debian 12. A dynamically linked binary worked with the container's
existing C++ library; no compiler installation or library replacement was needed
in the final container. Native benchmarking uses normal RKNN flags, not the
unstable vendor per-operation profiler described below.

## Original measured results (2026-12-01)

The final FastAPI integration test uploaded the original MP4 and background
through HTTP, processed every frame, downloaded each output and decoded it again.

| Mode | Frames | NPU inference FPS | End-to-end FPS | Processing time |
|---|---:|---:|---:|---:|
| Remove, white | 122 | 3.54 | 2.85 | 42.75 s |
| Replace, original background image | 122 | 3.54 | 2.88 | 42.36 s |

Both downloaded H.264 videos contain 122 frames at 1280x720 and retain the
23.976 FPS playback rate. These processing speeds are **below real time**.
Reports: `outputs/api_validation.json`; videos: `outputs/api-remove.mp4` and
`outputs/api-replace.mp4`. Invalid input, missing background, busy HTTP 409,
download MIME type and HTTP 206 video range requests were also checked.

PyTorch-to-ONNX maximum error over three sample frames was 0.0000135. Actual
FP16 NPU-to-ONNX whole-image alpha MAE was 0.0050 / 0.0080 / 0.0068 on frames
0 / 60 / 120. Fractional-alpha pixels (`0.05 < reference alpha < 0.95`) had MAE
0.0779 / 0.1281 / 0.1130, with isolated maximum errors around 0.65. This is a
functional reproduction with visible edge drift, **not pixel-equivalent** to
PyTorch. The optional strict edge threshold of 0.08 fails on two frames.
`outputs/validation.jpg` shows original / actual NPU alpha / replacement.

`outputs/compiled_targets.json` records the compiler assignments: all compute
operators, including the 16 `exNorm` and 9 `Resize` operators, target NPU. Only
the graph's InputOperator and OutputOperator target CPU. CPU video decoding,
resizing, composition and encoding are included in end-to-end timing.

## Model and preprocessing

The untouched upstream model runs with `inference=True`, returning only the
fusion alpha matte; the two training-only prediction heads are pruned. Export
uses fixed NCHW `[1,3,512,896]`, ONNX opset 11. Input is RGB, normalized by
`(x - 127.5) / 127.5`. RKNN embeds that normalization and therefore accepts
**uint8 RGB NHWC**. Do not normalize it a second time.

The original Fine detail width follows the sample's landscape aspect ratio and the upstream
512 reference-size / multiple-of-32 convention. Frames are resized to this fixed
shape for the selected profile. Other aspect ratios are supported but stretched during model inference;
for best quality export a separate shape appropriate to those videos. Output
composition returns to the source dimensions and source FPS, without dropping
frames. Odd output dimensions are padded by at most one pixel for H.264.

FP16 is used without INT8 quantization to retain fractional alpha at hair edges.
Matting uses soft alpha, bilinear upsampling and `foreground * alpha + background
* (1-alpha)`, without thresholding or morphological erosion. The output is a
composite, not an estimated clean foreground color: spill/halos and difficult
hair/background mixtures can remain. No temporal smoothing or retraining is used.
MP4/H.264 does not carry alpha here: **Remove background** produces white, as in
the upstream video implementation. **Replace background** composites your image.

## Tested system and compatibility

The board was freshly flashed with Armbian 26.11.3 / Ubuntu 26.04 aarch64,
kernel `6.1.172-vendor-rk35xx`, 8 GB RAM. Its host Python 3.14 is outside the
official RKNN wheel versions. All project dependencies therefore run in an
isolated Debian 12 / Python 3.11 container; host Python is unchanged.

The base is Seeed's preinstalled container:
`ghcr.io/seeed-projects/recomputer-rk-llm/llm/deepseek-r1-distill-qwen-1.5b@sha256:731f76ea929ff7b370345965aec0d83a95d8296a4bf60c806570d7232d668bd8`.
The application overrides its entrypoint, avoiding the LLM server and its
frequency-setting script. RKNN Toolkit2 and Runtime are **2.5.0**, driver **0.9.8**.
See `outputs/environment.json` and `outputs/validation-final.log` for evidence.
`rknn_backend.py` calls the official C API directly through ctypes, checks all
return codes and tensor shapes, copies float outputs before releasing SDK
buffers, and records the SDK-reported runtime and driver versions.

Compatibility fixes:

* GUI OpenCV required an absent `libGL.so.1`; use headless OpenCV 4.11.0.86.
* Lite2's container detection required `/proc/device-tree/compatible`, whose
  target `/sys/firmware` is masked by this Docker configuration. Instead of
  weakening container isolation, the final backend uses the official C API
  and `/dev/dri` directly. It still executes the actual RKNN model on the NPU.
* Pin NumPy 1.26.4 and ONNX Runtime 1.20.1 for the Toolkit2 dependencies.
* The graph contains 16 `InstanceNormalization` nodes and 9 bilinear `Resize`
  nodes. Toolkit2 2.5.0 compiled these successfully for RK3576. No operator or
  pretrained-weight replacement was needed. Compiler fusions and tiling are
  retained in `outputs/conversion.log`.
* An equivalent centered-variance decomposition (ONNX maximum change below
  0.000001) was re-fused by the compiler and did not improve NPU accuracy.
  `tools/rewrite_norm.py` preserves that experiment.
* Placing all 16 normalization nodes on CPU using their transformed `#1` names
  compiled, but did not improve accuracy and reduced throughput to about 0.55
  FPS. That candidate was rejected. `--cpu-norm` reproduces it; its log is kept.
  The exact remaining source of FP16 drift is unresolved.
* Vendor `RKNN_FLAG_COLLECT_PERF_MASK` caused a native crash in `rknn_run` on
  this combination. Production does not enable it. The failed profiler log is
  preserved; FPS uses ordinary synchronous calls. Compiler target assignments
  are recorded separately rather than claiming a successful runtime profiler.

## Reproduce export and validation

If obtaining source separately, clone upstream into `upstream/` and check out
commit `88ba12e729312c61cd786ff78beb35b2fc32b889`.

```bash
git clone https://github.com/sommo-io/modnet upstream
git -C upstream checkout 88ba12e729312c61cd786ff78beb35b2fc32b889
# On a PyTorch/ONNX development machine (tested export: Windows Python 3.12,
# PyTorch 2.13.0 CPU; install matching torch/torchvision for your machine):
pip install torch torchvision onnx onnxruntime opencv-python-headless
python tools/export_onnx.py --height 512 --width 896
```

The exporter extracts `modnet_photographic_portrait_matting.ckpt` from upstream's
`modnet_weights.zip`, removes only the DataParallel key prefix, strictly loads
all parameters, exports and checks ONNX, then compares frames 0, 60, 120 of the
original `assets/sample_video/sample.mp4` against PyTorch. SHA256 provenance and
numerical errors are saved in `models/export.json`. Normal InstanceNorm uses
per-image statistics even in evaluation mode; the export warning about its
training flag does not mean model training occurred.

On Linux aarch64 / CPython 3.11, install the official
[Toolkit2 wheel](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/packages/arm64)
with the pinned conversion dependencies, then replace GUI OpenCV:

```bash
python -m venv --system-site-packages /opt/convert
/opt/convert/bin/pip install -r requirements-convert.txt
/opt/convert/bin/pip install rknn_toolkit2-2.5.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
/opt/convert/bin/pip uninstall -y opencv-python
/opt/convert/bin/pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
mkdir -p outputs
/opt/convert/bin/python tools/convert_rknn.py > outputs/conversion.log 2>&1
/opt/convert/bin/python tools/validate_npu.py > outputs/validation-final.log 2>&1
# Optional, expected to fail on the measured FP16 edge differences:
/opt/convert/bin/python tools/validate_npu.py --strict-edges
```

The converter explicitly selects `rk3576`, embeds normalization, disables
quantization, checks every API return code and records the model hashes.
Validation compares real C API outputs to the saved ONNX alpha tensors, including
MAE on fractional-alpha pixels, and creates `outputs/validation.jpg` (original,
alpha, replacement). These comparisons measure conversion fidelity, not accuracy
against labeled ground truth. Inspect hair edges visually as well.

## Video command line

```bash
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/removed.mp4
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/replaced.mp4 \
  --background upstream/assets/background/background.jpg
python modnet_engine.py upstream/assets/sample_video/sample.mp4 outputs/fast.mp4 \
  --model models/fast/modnet_rk3576_fp16.rknn
# Inside the deployed container, use /opt/convert/bin/python for these commands.
# Do not run CLI inference concurrently with a WebUI job when benchmarking.
```

The CLI defaults to the original Fine detail model; the WebUI defaults to Balanced.

An adjacent JSON report records measured timings. NPU FPS is
`processed frames / sum(blocking RKNN inputs_set/run/outputs_get/release times)`
including runtime overhead and the output copy, excluding two warm-up calls. It is not a
device-only hardware counter. E2E FPS includes warm-up, decode, preprocessing,
NPU calls, blending, H.264 encoding and audio mux; it excludes model loading and
upload. Video playback FPS is preserved separately and does not indicate that
inference is real time. FFmpeg preserves optional source audio by encoding AAC.

## Application details

`server.py` serializes jobs on one NPU context, swapping it when the profile
changes. Run **one worker**. `POST /api/jobs` accepts `profile=balanced|fast|quality`
and defaults to Balanced. Model loading/switching remains outside FPS timing.
Jobs use generated IDs, saved progress and per-job media files under `data/`.
An interrupted job is reported as interrupted after restart. Processing failures
are shown in English rather than returning an invented result. Files are kept
until manually removed; there is no automatic retention policy. This is a LAN
demo without authentication. Limits: MP4 256 MB, image 32 MB, 3840x2160 maximum
video resolution. Background images are stretched to the source video size.
Original-preview playback depends on the browser supporting the uploaded MP4's
codec; results are H.264/AAC for browser playback. The original sample was checked
via HTTP range requests; automated browser screenshot capture timed out.

Run `python tools/test_api.py --url http://127.0.0.1:8093` inside the service
container for the full real-NPU integration test. It intentionally runs two
complete Balanced jobs and saves downloaded outputs under `outputs/optimization`.
Use `--profiles balanced fast quality --single-mode-per-profile` to also check
switching through every profile. `tools/environment.py` records the
actual runtime library hash and installed versions. Core source files:

* `modnet_engine.py`: streaming decode, soft alpha composition, H.264/AAC encode.
* `rknn_backend.py`: official C API binding; ABI reference in `vendor/rknn_api.h`.
* `server.py`, `web/index.html`: FastAPI jobs and responsive English interface.
* `tools/export_onnx.py`, `tools/convert_rknn.py`: conversion and provenance.
* `tools/validate_npu.py`: real-frame numerical and visual comparison.

## Sources and limits

See [THIRD_PARTY.md](THIRD_PARTY.md). Official model:
[ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet). Official toolchain:
[Rockchip RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2).
The demonstration video is short (122 frames, 1280x720, approximately 5.09 s).
It does not establish accuracy on arbitrary people, scenes or motion.
