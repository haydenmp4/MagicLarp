"""Local 480p DAVIS-17 sample. No network, UI or Resolve calls. See docs/V3.md."""
import io, json, os, sys, time, zipfile
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image

if os.getenv('ML_BACKUP'):
    sys.path.insert(0,os.environ['ML_BACKUP'])
from app import ofx_worker as worker
from app.runtime import HOME, valid
D=HOME/'compare-v3'
sys.path.append(str(D/'deps'))
SEQUENCES=['bike-packing','bmx-trees','dance-twirl','dogs-jump','judo','parkour','lab-coat','motocross-jump']
def frame(z,name,i):
    base=f'480p/{name}/{i:05}'
    img=cv2.imdecode(np.frombuffer(z.read('DAVIS/JPEGImages/'+base+'.jpg'),np.uint8),1)
    seg=np.asarray(Image.open(io.BytesIO(z.read('DAVIS/Annotations/'+base+'.png'))))
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB),seg

def metrics(m,lab,prev=None):
    gt=lab==1
    other=(lab>1)&(lab<255)
    m=m&(lab!=255)
    def edge(a):
        return cv2.morphologyEx(a.astype('uint8'),cv2.MORPH_GRADIENT,None)
    a,b=edge(gt),edge(m)
    def recall(a,b):
        return float((a*cv2.dilate(b,None,iterations=2)).sum())/max(1,int(a.sum()))
    p,r=recall(a,b),recall(b,a)
    def center(a):
        mom=cv2.moments(a.astype('uint8'))
        return np.array([mom['m10'],mom['m01']])/max(1,mom['m00'])
    drift=np.linalg.norm(center(gt)-center(m)) if m.any() else np.hypot(*gt.shape)
    ratio=(m&gt).sum()/max(1,(gt|m).sum())
    thin=gt&(cv2.morphologyEx(gt.astype('uint8'),cv2.MORPH_OPEN,np.ones((7,7),np.uint8))==0)
    return dict(iou=ratio,boundary=2*p*r/max(1.e-6,p+r),drift=drift,
                fp=(m&~gt).sum()/max(1,m.sum()),other=int((m&other).sum()>(m&gt).sum()),
                fine=int((thin&m).sum()),total=int(thin.sum()),
                jitter=abs(float(ratio)-prev) if prev is not None else 0.)

def infer(sessions,img,code,point,i,detail=False,prior=None,seq=0):
    h,w=img.shape[:2]
    opts=list(worker.DEFAULTS)
    opts[-1]=65
    if detail:opts[5]=opts[9]=1
    accuracy=int(os.getenv('ML_ACCURACY',5))
    if accuracy!=5:opts.append(accuracy)
    payload=point+b'|'+','.join(map(str,opts)).encode()
    if prior is not None:payload+=b'|'+prior.tobytes()
    header=worker.HEADER.pack(w,h,i,code,0,0,seq,5,-4,len(payload),1,-150)
    if i==0:sessions.anchor=img
    buf=io.BytesIO(header+payload)
    class Response(io.BytesIO):
        def write(self,b):
            if len(b)==5 and b[:1]==b'G':
                index=worker.INDEX.unpack(b[1:])[0]
                pos=buf.tell()
                buf.write(b'D'+(sessions.anchor if index==0 else img).tobytes())
                buf.seek(pos)
                return 5
            return super().write(b)
    output=Response()
    try:worker.process_requests(buf,output,None,sessions)
    except EOFError:pass
    out=output.getvalue()
    assert out[:1]==b'S' and len(out)==2+w*h
    return np.frombuffer(out,np.uint8,offset=2).reshape(h,w)

def run(name,code=768,limit=20,external=None):
    import psutil
    proc=psutil.Process()
    folder=D/name
    folder.mkdir(exist_ok=True)
    z=zipfile.ZipFile(D/'DAVIS.zip')
    results=[]
    sessions=worker.Sessions()
    torch.cuda.reset_peak_memory_stats()
    for n,clip in enumerate(SEQUENCES):
        previous=None
        for i in range(limit):
            img,lab=frame(z,clip,i)
            if not i:
                h,w=lab.shape
                x,y=cv2.minMaxLoc(cv2.distanceTransform((lab==1).astype('uint8'),cv2.DIST_L2,5))[3]
                point=f'+{round((x+.5)/w*1e6):06}{round((y+.5)/h*1e6):06}'.encode()
            start=time.perf_counter()
            a=external(img,clip,i) if external else infer(sessions,img,code,point,i,'ultraq' in name or 'extreme' in name,seq=n)
            t=time.perf_counter()-start
            if not external and sessions.nodes[0].cpu:raise RuntimeError("Unexpected CPU fallback")
            values=metrics(a>127,lab,previous)
            previous=values['iou']
            results.append(dict(clip=clip,i=i,sec=t,**values))
            cv2.imwrite(str(folder/f'{clip}-{i}.png'),a)
        print(name,clip,round(np.mean([r['iou'] for r in results[-limit:]]),3),flush=True)
    memory=[round(proc.memory_info().peak_wset/2**20),round(torch.cuda.max_memory_allocated()/2**20)]
    (folder/'data.json').write_text(json.dumps([memory,results]))
    report(name)
    sessions.close()

def report(name):
    memory,rows=json.loads((D/name/'data.json').read_text())
    avg=lambda key:np.mean([r[key] for r in rows])
    warm=[r for r in rows if r['i']]
    print(name,len(rows),*[round(avg(k),5) for k in ['iou','boundary','fp','drift']],
          round(np.mean([r['jitter'] for r in warm]),5),sum(r['other'] for r in rows),
          round(avg('fine')/avg('total'),5),round(1/np.mean([r['sec'] for r in warm]),2),memory,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.cuda.set_per_process_memory_fraction(3072*2**20/torch.cuda.get_device_properties(0).total_memory)
    for spec in sys.argv[1:]:
        if ':' not in spec:report(spec);continue
        name,code=spec.split(':')
        if name.startswith('trial'):
            model={'b':'Base Plus','l':'Large','s':'Small','t':'Tiny'}[name[5]]
            worker.settings=lambda size,cpu=False:worker.Settings(model,size,cpu)
        run(name,int(code),int(os.getenv('ML_LIMIT',20)))
