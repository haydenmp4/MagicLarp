"""A bent arm against the chest, including a real closure and a false fill."""
import numpy as np
import cv2


def scene(i, closed=False):
    y,x = np.indices((240,360))
    bg = np.full((240,360,3),(22,146,159),np.uint8)
    bg[(y+2*x)%79<6] = (22,136,153)
    a = np.zeros((240,360),np.uint8)
    a[43:230,65:168]=255
    cv2.circle(a,(114,45),32,255,-1)
    cv2.line(a,(148,62),(214+i,132),255,25)
    cv2.line(a,(214+i,132),(148,154),255,24)
    gap = np.zeros_like(a)
    cv2.floodFill(a,None,(178,123),127)
    gap[a==127]=255
    a[gap!=0]=255 if closed else 0
    bg[a!=0]=[143,50,44]
    return bg,a,gap


if __name__=='__main__':
    import torch
    from app.ofx_worker import Tracker
    torch.set_num_threads(4)
    node=Tracker()
    node.cpu=not torch.cuda.is_available()
    node.key=(360,240,21248,())
    print('SAM 2.1 Small', 'CPU' if node.cpu else torch.cuda.get_device_name(0))
    for closed in (False,True):
        for i in range(4):
            rgb,truth,gap=scene(i,closed and i>0)
            prediction=truth.copy()
            if i:
                prediction[gap!=0]=255
            out=node.parts.update(i,rgb,prediction,node.query)
            if i:
                restored=np.count_nonzero((out<128)&(gap!=0))
                extra=np.count_nonzero((out<128)&(truth!=0))
                print('closed',closed,'frame',i,restored,cv2.countNonZero(gap),'extra',extra,flush=True)
                assert extra<20
                assert restored==0 if closed else restored>.90*cv2.countNonZero(gap)
