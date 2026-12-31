"""Use sequential live requests with CC0 footage and separately scored known shapes."""
from app.runtime import HOME
from app.ofx_worker import Tracker
from app.refinement import refine
from tests.continuity import shot
import cv2, numpy as np, time, torch, hashlib

def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    f=HOME/'Big_City_Life.webm'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='2834fbc411cc59f06a63f9ac7ce9ba5b748b67242d1b36a4b18043a070a7966a'
    c=cv2.VideoCapture(str(f))
    t=Tracker()
    t.capacity=24<<20
    pos=[(344,122),(370,125),(400,120),(411,130),(443,125),(435,132)]
    neg=[(183,200),(250,130),(286,153),(272,141),(284,134),(291,129),(300,130),(360,110)]
    hits=[]; leaks=[]; areas=[]
    start=time.perf_counter()
    for i in range(85):
        ok,img=c.read()
        assert ok
        frame=cv2.cvtColor(cv2.resize(img,(480,270)),cv2.COLOR_BGR2RGB)
        if i==0:ref=frame
        scores=t.live((480,270,512,((344/480,122/270,1),)),i,lambda j:ref if j==0 else frame)
        alpha=refine(scores,{'Model size':512,'Cleanup':1})
        if not i:cold=time.perf_counter()-start;start=time.perf_counter()
        if not i%12:
            k=i//12
            if k<len(pos):hits.append(int(alpha[pos[k][1],pos[k][0]]>=128))
            leaks.append(int(alpha[neg[k][1],neg[k][0]]>=128))
            areas.append(round(float((alpha>=128).mean()),3))
    print("street",hits,leaks,areas,"cold",round(cold,2),"fps",round(84/(time.perf_counter()-start),2),flush=True)
    t.reset()
    for size in (512,384):
        vals=[];switch=0;hidden=[];masks=[]
        start=time.perf_counter()
        for i in range(81):
            scores=t.live((480,270,size,((90/480,132/270,1),)),i,shot)
            pred=refine(scores,{'Model size':size,'Cleanup':1})>127
            gt=shot(i)[:,:,0]>200
            switch+=int(pred[132,365])
            if gt.any():
                y,x=np.where(pred)
                edge=lambda a:cv2.morphologyEx(a.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
                a,b=edge(gt),edge(pred)
                close=cv2.dilate(a,np.ones((5,5),np.uint8))
                recall=(a*cv2.dilate(b,np.ones((5,5),np.uint8))).sum()/a.sum()
                precision=(b*close).sum()/max(1,int(b.sum()))
                vals.append([(gt&pred).sum()/(gt|pred).sum(),2*precision*recall/max(1e-8,precision+recall),np.hypot(x.mean()-90-2*i,y.mean()-132) if x.size else 480])
                masks.append(np.roll(pred,-2*i,axis=1))
            else:hidden.append(int(pred.sum()))
        print(size,"IoU boundary-F2px drift",np.mean(vals,0),"distractor hits",switch,"hidden",hidden,"chatter pixels",np.logical_xor(masks[1:],masks[:-1]).sum((1,2)).mean(),"fps",81/(time.perf_counter()-start),flush=True)
        t.reset()
if __name__=='__main__':main()
