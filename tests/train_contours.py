"""Reproduce the small contour classifier. Only generated data, no downloads."""
import cv2
import numpy as np
from app.contours import regions


def sample(rng,i):
    ri=rng.integers
    truth=np.zeros((160,200),np.uint8)
    x=int(ri(79,111))
    truth[62:113,x-32:x+33]=255
    if i%3==0:
        for d in range(-2,3):
            cv2.line(truth,(x+12*d,66),(x+int(ri(13,20))*d,int(ri(7,37))),255,int(ri(4,11)))
    elif i%3==1:
        for sign in (-1,1):
            cv2.line(truth,(x+sign*13,106),(x+sign*int(ri(9,39)),154),255,int(ri(9,23)))
    else:
        cv2.line(truth,(x-24,88),(x-64,130),255,int(ri(11,22)))
    rgb=np.empty((*truth.shape,3),np.uint8)
    rgb[:]=ri(20,220,3)
    rgb[:,:x+int(ri(-40,45))]=ri(20,220,3)
    if i%4==0:
        for v in range(15,160,28):rgb[v:v+2]=ri(20,220,3)
    rgb[truth>0]=ri(20,220,3)
    for _ in range(int(ri(1,6))):
        y=int(ri(5,149))
        rgb[y:y+10][truth[y:y+10]>0]=ri(20,220,3)
    rgb=np.clip(rgb.astype(float)+rng.normal(0,ri(0,7),rgb.shape),0,255).astype(np.uint8)
    if i%2:rgb=cv2.GaussianBlur(rgb,(5,5),1.1)
    k=int(ri(5,22))
    proposed=cv2.morphologyEx(truth,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    if i%3==0:
        proposed[36:68,x-26:x+27]=255
    if i%3==1:
        proposed[110:int(ri(120,147)),x-16:x+16]=255
    if i%3==2:
        proposed[85:123,x-68:x-30]=255
    if i%5==0:proposed=truth.copy()
    if i%7==0:
        noise=rng.normal(0,15,(40,50,3)).astype(np.float32)
        rgb=np.clip(rgb+cv2.resize(noise,(200,160)),0,255).astype(np.uint8)
    shape=(int(ri(40,125)),int(ri(40,125)))
    proposed=cv2.resize(cv2.resize(proposed,shape,interpolation=cv2.INTER_AREA),(200,160))
    return rgb,truth,cv2.compare(proposed,128,cv2.CMP_GE)


def data(seed,number):
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(number):
        rgb,truth,mask=sample(rng,i)
        ids,features,ok=regions(rgb,mask,3)
        area=np.bincount(ids.ravel(),minlength=len(ok))
        bg=np.bincount(ids[truth==0],minlength=len(ok))
        # Mixed components are unsafe to cut.
        rows.append(np.column_stack((features,bg>.94*area,area))[ok])
    return np.concatenate(rows)


def fit():
    cv2.setNumThreads(1)
    a=data(35260,1200)
    x,y=a[:,:-2],a[:,-2]
    w=np.zeros(x.shape[1])
    for _ in range(30):
        p=1/(1+np.exp(-x@w))
        w-=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+np.eye(len(w)),x.T@(p-y)+w)
    print('train',len(a),'positive',int(y.sum()),tuple(map(float,w.round(5))))
    b=data(7904,300)
    score=b[:,:-2]@w
    for thr in (1.,2.,2.55,3.,4.):
        use=score>thr
        print(thr,'patches',use.sum(),'true',b[use,-2].sum(),'available',b[:,-2].sum(),
              'unsafe pixels',b[use&(b[:,-2]==0),-1].sum())

if __name__=='__main__':fit()
