# Third-party sources

The `upstream/` directory is an unchanged checkout of
https://github.com/sommo-io/modnet at commit
`88ba12e729312c61cd786ff78beb35b2fc32b889`.
It supplies MODNet architecture code, the original `assets/sample_video/sample.mp4`,
background and portrait images, and `modnet_weights.zip`.
The photographic checkpoint is extracted from that archive with no training or
weight changes; its SHA256 is in `models/export.json`.

MODNet authors and official pretrained model documentation:
https://github.com/ZHKKKe/MODNet (Apache License 2.0).
The sommo-io fork does not include a root license file; retain this attribution
and review upstream asset/model terms before redistributing it commercially.

Rockchip tools and runtime: https://github.com/airockchip/rknn-toolkit2
(their respective licenses apply).
The base container is supplied by Seeed Studio; its digest is recorded in README.
FFmpeg is provided by imageio-ffmpeg; the included binary and x264 retain their
own license terms.
