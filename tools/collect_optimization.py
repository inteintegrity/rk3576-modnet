"""Collect the new measured model profiles and optimization artifacts."""
from pathlib import Path
import tarfile
root=Path(__file__).resolve().parents[1]
with tarfile.open(root/'optimization-results.tar.gz','w:gz') as tar:
    for folder in ['models/balanced','models/fast','outputs/optimization']:
        for path in (root/folder).rglob('*'):
            if path.is_file() and path.suffix in ('.onnx','.rknn','.json','.jpg','.png','.mp4'):
                tar.add(path,arcname=path.relative_to(root))
    tar.add(root/'cpp/benchmark',arcname='cpp/benchmark')
    for name in ['conversion-balanced.log','conversion-fast.log','language-benchmark.log','profiles-benchmark.log','api-profiles-test.log']:
        tar.add(root/name,arcname='outputs/optimization/'+name)
