"""Compare outline trimming with the same incoming alpha for both runs."""
import cv2,numpy as np
from app.contours import trace_outline
from tests.train_contours import sample

def evaluate():
    cv2.setNumThreads(2)
    rng=np.random.default_rng(7904)
    for i in range(3):
        errors=np.zeros(4,int)
        for j in range(100):
            img,gt,a=sample(rng,i+3*j)
            b=trace_outline(a,img,3,65,())
            errors+=[np.count_nonzero((a>0)&(gt==0)),np.count_nonzero((b>0)&(gt==0)),
                     np.count_nonzero((a==0)&(gt>0)),np.count_nonzero((b==0)&(gt>0))]
        print(i,errors)
    from tests.compare3 import D,zipfile,frame,SEQUENCES
    z=zipfile.ZipFile(D/'DAVIS.zip')
    for name in SEQUENCES:
        correct=damaged=0
        for i in range(12):
            img,lab=frame(z,name,i)
            a=cv2.imread(str(D/'before35260'/f'{name}-{i}.png'),0)
            b=trace_outline(a,img,5,65,())
            correct+=np.count_nonzero((a>=128)&(b<128)&(lab!=1))
            damaged+=np.count_nonzero((a>=128)&(b<128)&(lab==1))
        print(name,correct,damaged)

if __name__=='__main__':evaluate()
