"""Offline motion checks. Separate gap errors from subject lost by over-cutting."""
from tests.detail3 import point,infer,worker,cv2,np,torch
import os

def scene(kind,i):
    y,x=np.indices((270,360))
    img=np.full((270,360,3),[65,47,35],np.uint8)
    if kind==0:
        img[x<156]=[175,129,94]
        img[70:240:20,140:260]=160
    if kind==1:
        img[:]=[160,138,117]
        img[::13]=[118,109,105]
    if kind==2:
        img[:]=[29,48,65]
        img[130:225,140:235]=[68,83,87]
        for k in range(6):img[139+k*13:141+k*13,140:235]=170
    if kind==3:
        img[:]=[202,216,220]
        img[(x+y)%39<3]=151
    a=np.zeros((270,360),np.uint8)
    u=163+2*i
    cv2.ellipse(a,(230,154),(38,48),0,0,360,255,-1)
    cv2.ellipse(a,(223,268),(98,70),0,0,360,255,-1)
    a[177:240,210:259]=255
    cv2.line(a,(112,225),(u,104),255,36)
    cv2.line(a,(112,225),(169,239),255,40)
    cv2.ellipse(a,(u,94),(23,26),0,0,360,255,-1)
    cv2.line(a,(u+9,108),(u+42,104+i),255,10)
    for j in range(-2,2):
        cv2.line(a,(u+6+10*j,82),(u+6+(13+i)*j,38+abs(j)*8),255,7)
    img[a!=0]=[203,150,119]
    img[(a!=0)&(y>202)&(x>136)]=[45,97,138]
    for xx in (218,244):cv2.circle(img,(xx,148),3,(46,42,48),-1)
    cv2.line(img,(220,177),(240,177),(122,66,44),2)
    fingers=(x>u-32)&(x<u+26)&(y>47)&(y<86)
    opening=(x>127)&(x<206)&(y>108)&(y<210)
    return cv2.GaussianBlur(img,(3,3),.74 if kind!=3 else 1.1),a,fingers,opening

def run():
    torch.set_num_threads(5)
    cv2.setNumThreads(2)
    sessions=worker.Sessions()
    for kind in range(4):
        rows=[]
        for i in range(6):
            img,a,f,g=scene(kind,i)
            prompts=point(img,233,173)+point(img,165,95)+point(img,230,246)+point(img,119,203)
            out=infer(sessions,img,21248,prompts,i,seq=kind)
            m=out>=128
            fp=m&(a==0)
            rows.append([int((fp&f).sum()),int((fp&g).sum()),int(fp.sum()),int(((~m)&(a!=0)).sum()),int(((~m)&(a!=0)&f).sum())])
            if os.getenv('ML_GAP_LOG'):
                np.save(os.path.join(os.environ['ML_GAP_LOG'],f'full{kind}-{i}.npy'),out)
        print(kind,np.sum(rows,axis=0),'cpu',sessions.nodes[0].cpu,flush=True)
    sessions.close()

if __name__=='__main__':run()
