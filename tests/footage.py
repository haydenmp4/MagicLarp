from app.runtime import HOME,valid
import cv2,torch,time
import numpy as np
from PIL import Image
from app.ofx_worker import Tracker,DEFAULTS
from app.subject import subject_box
from app.mask_quality import refine_band
from app.refinement import refine

def run():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    c=cv2.VideoCapture(str(HOME/"Big_City_Life.webm"))
    clip=[]
    for i in range(28):
        clip.append(cv2.cvtColor(cv2.resize(c.read()[1],(480,270)),cv2.COLOR_BGR2RGB))
    person=((344/480,122/270,1),)
    print('person box',subject_box(clip[0],[(344,122,1)],2),flush=True)
    for mode in [0,2]:
        t=Tracker()
        t.options=DEFAULTS[:4]+(mode,)+DEFAULTS[5:]
        start=time.perf_counter()
        for i in range(28):
            mask=t.live((480,270,512,person),i,lambda j:clip[j])
            if i==0:print('selection',mode,mask[122,344],round(float((mask>=128).mean()),3),flush=True)
        print('28 frames',mode,time.perf_counter()-start,mask[120,400],mask[140,260],flush=True)
        t.reset()
        t.engine.release()
    path=HOME/"compare-v2/microtd.gif"
    assert valid(path,"7f7eb706fe3f582cfb8f6d8705a33b637a934c66fd8fadad94ec76522b38fe1b")
    game=Image.open(path)
    def read(i):
        game.seek(120+i)
        return np.array(game.convert("RGB"))
    key=(256,128,512,((72/256,72/128,1),))
    start=time.perf_counter()
    samples=[]
    for i in range(48):
        a=t.live(key,i,read)
        samples.append((a[72,72]>127,a[54,170]>127,(a>127).mean()))
    print('MicroTD 48 frames',time.perf_counter()-start,np.mean(samples,axis=0),flush=True)
    t.reset()
    for w,h in [(1920,1080),(2560,1440),(3840,2160)]:
        def sample(i):
            x=cv2.warpAffine(clip[i],cv2.getRotationMatrix2D((344,122),i*6,1),(480,270))
            return cv2.resize(cv2.blur(x,(7,1)),(w,h))
        start=time.perf_counter()
        for i in range(4):
            scores=t.live((w,h,512,person),i,sample)
            alpha=refine(scores,{"Model size":512,"Cleanup":1})
            alpha=refine_band(alpha,sample(i),scores,4,55,10,1,50,50,10)
            assert alpha.shape==(h,w) and np.isfinite(alpha).all()
        print(w,h,'4 rotated motion blur frames',time.perf_counter()-start,round(float((alpha>127).mean()),4),flush=True)
        t.reset()
if __name__=='__main__':run()
