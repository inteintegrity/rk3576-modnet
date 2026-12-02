FROM ghcr.io/seeed-projects/recomputer-rk-llm/llm/deepseek-r1-distill-qwen-1.5b@sha256:731f76ea929ff7b370345965aec0d83a95d8296a4bf60c806570d7232d668bd8
WORKDIR /workspace
COPY requirements.txt requirements-convert.txt /tmp/
RUN python -m venv --system-site-packages /opt/convert \
 && /opt/convert/bin/pip install -r /tmp/requirements-convert.txt -r /tmp/requirements.txt \
 && /opt/convert/bin/pip install --no-deps https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknn-toolkit2/packages/arm64/rknn_toolkit2-2.5.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
 && /opt/convert/bin/pip install 'protobuf>=4.21,<=4.25.4' fast-histogram tqdm \
 && /opt/convert/bin/pip uninstall -y opencv-python \
 && /opt/convert/bin/pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
ENTRYPOINT ["/opt/convert/bin/python"]
CMD ["-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8093", "--workers", "1"]
