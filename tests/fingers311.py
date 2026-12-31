"""Small, moving fingers. Compare actual SAM crop results against known geometry."""
import numpy as np
import cv2


def scene(i, hidden=False):
    a = np.zeros((144,224),np.uint8)
    rgb = np.full((*a.shape,3),[26,67,78],np.uint8)
    rgb[:,139:143] = 114
    cv2.ellipse(a,(132,134),(70,55),0,0,360,255,-1)
    cv2.line(a,(55+i,63),(84,112),255,21)
    a[44:66,43+i:70+i]=255
    if not hidden:
        for j in range(4):
            a[28+abs(j-2)*2:44,44+i+7*j:48+i+7*j] = 255
    rgb[a!=0] = [147,65,55]
    rgb[:68][a[:68]!=0] = [17,14,22]
    return rgb,a


if __name__=='__main__':
    import torch
    from app.ofx_worker import Tracker
    torch.set_num_threads(4)
    node = Tracker()
    node.cpu = not torch.cuda.is_available()
    node.key = (224,144,21248,())
    print("SAM 2.1 Small", "CPU" if node.cpu else "CUDA")
    for hidden in (False,True):
        for i in range(4):
            rgb,truth = scene(i,hidden and i>0)
            scores = truth.copy()
            if i:
                scores[:44]=0
            out = node.parts.update(i,rgb,scores,node.query)
            if i:
                selected = out[:44]>=128
                gt = truth[:44]>0
                correct = int((selected & gt).sum())
                extra = int((selected & ~gt).sum())
                print(hidden, i, correct, int(gt.sum()), extra)
                assert correct >= .90 * gt.sum() and extra <= (0 if hidden else 4)
