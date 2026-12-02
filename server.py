"""Single-worker LAN FastAPI app. One actual NPU job at a time."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import threading
import uuid
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from modnet_engine import Matting, process, ROOT, MODEL_PROFILES

DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
gate=threading.Lock()
state_lock=threading.Lock()
jobs={}
engine=None

@asynccontextmanager
async def lifespan(app):
    global engine
    engine=Matting(MODEL_PROFILES['balanced'])
    yield
    # Wait for any active job before releasing its NPU context.
    with gate:
        if engine: engine.close()

app=FastAPI(title='MODNet Studio',lifespan=lifespan)

@app.middleware('http')
async def limit_body(request,call_next):
    length=request.headers.get('content-length')
    if length and int(length)>300*1024*1024:
        return JSONResponse({'detail':'Upload limit: 300 MB per request'},status_code=413)
    return await call_next(request)

@app.get('/')
def home(): return FileResponse(ROOT/'web/index.html')

@app.get('/api/health')
def health():
    return {'ready':engine is not None,'busy':gate.locked(),'backend':'RK3576 NPU / RKNN C API',
            'sdk':engine.runtime.version if engine else None,
            'profile':engine.profile if engine else None,'model_shape':engine.shape if engine else None,
            'profiles':list(MODEL_PROFILES)}

@app.get('/sample.mp4')
def sample(): return FileResponse(ROOT/'upstream/assets/sample_video/sample.mp4',media_type='video/mp4')

def update(identifier,**values):
    with state_lock:
        jobs[identifier].update(values)
        (DATA/identifier/'job.json').write_text(json.dumps(jobs[identifier],indent=2))

def worker(identifier,source,output,background,profile):
    global engine
    try:
        update(identifier,status='processing')
        if engine is None or engine.profile!=profile:
            if engine: engine.close()
            engine=None
            engine=Matting(MODEL_PROFILES[profile])
        result=process(engine,source,output,background,
                       lambda n,total:update(identifier,frames=n,total=total))
        update(identifier,status='done',metrics=result)
    except Exception as error:
        update(identifier,status='error',error=str(error))
    finally: gate.release()

async def save(upload,path,limit):
    size=0
    try:
        with path.open('wb') as f:
            while chunk:=await upload.read(1024*1024):
                size+=len(chunk)
                if size>limit: raise HTTPException(413,'File too large')
                f.write(chunk)
        if not size: raise HTTPException(422,'Empty upload')
    finally: await upload.close()

@app.post('/api/jobs',status_code=202)
async def create_job(mode:Literal['remove','replace']=Form('remove'),
                     profile:Literal['quality','balanced','fast']=Form('balanced'),
                     use_sample:bool=Form(False),video:UploadFile|None=File(None),
                     background:UploadFile|None=File(None)):
    if not use_sample and (not video or Path(video.filename or '').suffix.lower()!='.mp4'):
        raise HTTPException(422,'Upload an MP4 video or use the original sample')
    if mode=='replace' and background is None: raise HTTPException(422,'Upload a background image')
    if not gate.acquire(blocking=False): raise HTTPException(409,'The NPU is busy. Try again when the current job finishes.')
    identifier=uuid.uuid4().hex
    folder=DATA/identifier
    folder.mkdir()
    try:
        source=folder/'original.mp4'
        if use_sample:
            shutil.copyfile(ROOT/'upstream/assets/sample_video/sample.mp4',source)
            if video: await video.close()
        else: await save(video,source,256*1024*1024)
        bg=None
        if mode=='replace':
            bg=folder/'background.image'
            await save(background,bg,32*1024*1024)
        elif background: await background.close()
        with state_lock: jobs[identifier]={'id':identifier,'status':'queued','frames':0,'total':0,'mode':mode,'profile':profile}
        threading.Thread(target=worker,args=(identifier,source,folder/'result.mp4',bg,profile),daemon=True).start()
        return {'id':identifier}
    except BaseException:
        gate.release()
        shutil.rmtree(folder)
        raise

def job(identifier):
    if len(identifier)!=32 or any(c not in '0123456789abcdef' for c in identifier):
        raise HTTPException(404,'Job not found')
    with state_lock:
        value=jobs.get(identifier)
        if value: return dict(value)
    path=DATA/identifier/'job.json'
    if not path.exists(): raise HTTPException(404,'Job not found')
    value=json.loads(path.read_text())
    if value['status'] in ('queued','processing'):
        value.update(status='error',error='The server restarted before this job finished. Submit again.')
    return value

@app.get('/api/jobs/{identifier}')
def status(identifier:str): return job(identifier)

@app.get('/api/jobs/{identifier}/{kind}')
def media(identifier:str,kind:Literal['original','result','download','metrics']):
    info=job(identifier)
    if kind!='original' and info['status']!='done': raise HTTPException(409,'Result is not ready')
    path=DATA/identifier/('original.mp4' if kind=='original' else 'result.json' if kind=='metrics' else 'result.mp4')
    return FileResponse(path,media_type='application/json' if kind=='metrics' else 'video/mp4',
                        filename='modnet-result.mp4' if kind=='download' else None)
