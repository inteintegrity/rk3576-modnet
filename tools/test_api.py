"""Integration smoke test against the live real-NPU server (runs both modes)."""
import argparse
import json
from pathlib import Path
import time
import requests
import cv2
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--url',default='http://127.0.0.1:8093')
p.add_argument('--profiles',nargs='+',choices=['balanced','fast','quality'],default=['balanced'])
p.add_argument('--single-mode-per-profile',action='store_true')
a=p.parse_args()
s=requests.Session()
url=a.url.rstrip('/')
assert s.get(url+'/api/health',timeout=10).json()['ready']
assert s.post(url+'/api/jobs',data={'mode':'replace','use_sample':'true'},timeout=10).status_code==422
assert s.post(url+'/api/jobs',data={'use_sample':'true','profile':'invalid'},timeout=10).status_code==422
assert s.get(url+'/api/jobs/../../secret',timeout=10).status_code==404
reports=[]
cases=[(profile,'remove' if i==0 else 'replace') for i,profile in enumerate(a.profiles)] if a.single_mode_per_profile else [(profile,mode) for profile in a.profiles for mode in ['remove','replace']]
for profile,mode in cases:
    with (root/'upstream/assets/sample_video/sample.mp4').open('rb') as video, (root/'upstream/assets/background/background.jpg').open('rb') as bg:
        response=s.post(url+'/api/jobs',data={'mode':mode,'profile':profile,'use_sample':'false'},
                        files={'video':('sample.mp4',video,'video/mp4'),
                               **({'background':('background.jpg',bg,'image/jpeg')} if mode=='replace' else {})},timeout=30)
    response.raise_for_status()
    identifier=response.json()['id']
    assert s.post(url+'/api/jobs',data={'use_sample':'true'},timeout=10).status_code==409
    deadline=time.monotonic()+600
    while time.monotonic()<deadline:
        job=s.get(url+f'/api/jobs/{identifier}',timeout=10).json()
        if job['status']=='error': raise RuntimeError(job)
        if job['status']=='done': break
        time.sleep(1)
    else: raise TimeoutError('Video job did not finish')
    m=job['metrics']
    assert m['frames']==122 and m['npu_fps']>0 and m['end_to_end_fps']>0
    assert m['profile']==profile
    assert m['model_shape'][2:]=={'quality':[512,896],'balanced':[384,640],'fast':[256,448]}[profile]
    assert abs(m['source_fps']-23.976)<0.01
    response=s.get(url+f'/api/jobs/{identifier}/download',timeout=30)
    assert response.status_code==200 and response.headers['content-type'].startswith('video/mp4')
    dest=root/f'outputs/optimization/api-{profile}-{mode}.mp4'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(response.content)
    cap=cv2.VideoCapture(str(dest))
    count=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        count+=1
        assert frame.shape[:2]==(720,1280)
    assert count==122
    cap.release()
    ranged=s.get(url+f'/api/jobs/{identifier}/result',headers={'Range':'bytes=0-255'},timeout=10)
    assert ranged.status_code==206 and len(ranged.content)==256
    report={'profile':profile,'mode':mode,'id':identifier,'metrics':m,'decoded_output_frames':count,'range_preview':True}
    reports.append(report)
    print(json.dumps(report),flush=True)
(root/'outputs/optimization/api_profiles_validation.json').write_text(json.dumps(reports,indent=2))
