"""Generate new moving RGB sequences with known mattes and run actual OFX inference."""
from tests.detail3 import point,infer,worker,cv2,np,torch


def shot(kind,i):
    y,x=np.indices((270,480))
    # Two different walls across the hand, and a cabinet beside the arm.
    img=np.where((x<222)[...,None],[182,128,89],[43,34,30]).astype(np.uint8)
    img[92:212,122:183]=[156,135,122]
    for v in range(98,211,19):
        img[v:v+2,122:183]=26
        img[v+4:v+8,140:161]=41
    a=np.zeros((270,480),np.uint8)
    cx=220+2*i
    if kind==0:
        cv2.ellipse(a,(cx,147),(35,41),0,0,360,255,-1)
        for j in range(-2,3):
            cv2.line(a,(cx+13*j,132),(cx+(15+i//3)*j,55+abs(j)*9),255,9)
    elif kind==1:
        a[50:149,cx-25:cx+25]=255
        for j in (-1,1):
            cv2.line(a,(cx+j*12,139),(cx+j*(14+i*2),239),255,19)
    else:
        cv2.line(a,(cx+23,25),(cx-10,228),255,53)
    img[a!=0]=[183,152,130]
    return cv2.GaussianBlur(img,(3,3),.7),a


def run():
    s=worker.Sessions()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    for kind in range(3):
        fp=fn=0
        for i in range(10):
            img,truth=shot(kind,i)
            m=infer(s,img,21248,point(img,220,130),i,seq=kind)
            fp+=np.count_nonzero((m>=128)&(truth==0))
            fn+=np.count_nonzero((m<128)&(truth>0))
        print(kind,'extra',fp,'missing',fn,flush=True)
    s.close()


if __name__=='__main__':run()
