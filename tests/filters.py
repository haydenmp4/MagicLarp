import time
import cv2,numpy as np,torch
from app.ofx_worker import gpu_blur

if __name__=='__main__':
    cv2.setNumThreads(2)
    rng=np.random.default_rng(2)
    for h in [360,1080]:
        a=rng.integers(0,256,(h,h*16//9),np.uint8)
        for sigma in [1,4,12,24]:
            times=[]
            for fun in (lambda:cv2.GaussianBlur(a,(0,0),sigma),lambda:gpu_blur(a,sigma)):
                b=fun()
                t=time.perf_counter()
                for i in range(6):
                    b=fun()
                times.append(round((time.perf_counter()-t)*1000/6,2))
            print(h,sigma,'CPU GPU ms',times,'mean diff',cv2.absdiff(b,cv2.GaussianBlur(a,(0,0),sigma)).mean(),flush=True)
