# Third-party sources

The retained model source and sample assets in `upstream/` are copied without
modification from
https://github.com/sommo-io/modnet at commit
`88ba12e729312c61cd786ff78beb35b2fc32b889`.
Only the required model architecture, original `assets/sample_video/sample.mp4`
and example background are retained. The full original project is linked above.
The photographic checkpoint was extracted from upstream's `modnet_weights.zip`
with no training or
weight changes; its SHA256 is in `models/export.json`.

MODNet authors and official pretrained model documentation:
https://github.com/ZHKKKe/MODNet (Apache License 2.0).
The sommo-io fork does not include a root license file; retain this attribution
and review upstream asset/model terms before redistributing it commercially.

Rockchip tools and runtime: https://github.com/airockchip/rknn-toolkit2
(their respective licenses apply).
The base container is supplied by Seeed Studio; its digest is recorded in README.
FFmpeg is provided by imageio-ffmpeg at installation; its binary and x264 retain their
own license terms.
