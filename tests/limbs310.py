"""Offline partial loss checks. Deliberately suppress a limb in the video
prediction and require a real current-frame SAM crop to restore it.
"""
import cv2
import numpy as np


def scene(i, kind, hidden=False):
    y, x = np.indices((288, 432))
    image = np.full((288,432,3), [58,75,84], np.uint8)
    image[y>250] = [94,100,100]
    image[x%80<2] = [74,94,99]
    a = np.zeros(image.shape[:2],np.uint8)
    cv2.ellipse(a,(213,49),(22,28),0,0,360,255,-1)
    cv2.line(a,(213,57),(213,95),255,24)
    cv2.rectangle(a,(182,85),(244,164),255,-1)
    cv2.line(a,(190,94),(154,118),255,21)
    cv2.line(a,(154,118),(118,109),255,19)
    cv2.line(a,(233,94),(282,102-i*2),255,23)
    cv2.line(a,(282,102-i*2),(329,83-i*4),255,18)
    cv2.ellipse(a,(339,78-i*4),(16,11),-24,0,360,255,-1)
    cv2.line(a,(199,161),(171+i*3,244),255,27)
    cv2.line(a,(171+i*3,244),(154+i*3,244),255,19)
    cv2.line(a,(225,162),(240-i*3,244),255,27)
    cv2.line(a,(240-i*3,244),(257-i*3,244),255,19)
    image[a>0]=[209,90,48]
    image[(a>0)&((y<80)&(x<255)|(x>319)|(x<127))]=[224,163,114]
    image[(a>0)&(y>155)]=[52,52,126]
    image[(a>0)&(y>233)]=[39,38,40]
    image[(a>0)&(y<38)]=[54,36,23]
    for xx in (206,221):
        cv2.circle(image,(xx,48),2,(40,30,27),-1)
    region = [(x>=255)&(y<140),(y>=177)&(x<211),(x>=319)][kind]
    if hidden:
        a[region]=0
        image[region]=[38,40,49]
    return cv2.GaussianBlur(image,(3,3),.68), a, region


def run():
    import torch
    from tests.detail3 import point, infer, worker
    from unittest.mock import patch
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    print('device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    original = worker.Tracker.tracked
    def drop(self,target,img,scores,*args):
        damaged = scores.copy()
        damaged[region] = 0
        return original(self,target,img,damaged,*args)
    sessions = worker.Sessions()
    with patch.object(worker.Tracker,'tracked',drop):
        for k,part in enumerate(('arm','leg','hand')):
            for hidden in (False, True):
                counts=[]
                for i in range(4):
                    img,a,region=scene(i,k,hidden and i>0)
                    p=b''.join(point(img,x,y) for x,y in [(213,107),(339,78),(178,228),(238,235),(214,51)])
                    result=infer(sessions,img,21248,p,i,seq=2*k+int(hidden))>=128
                    counts.append((int((result&region&(a>0)).sum()),int((region&(a>0)).sum()),int((result&region&(a==0)).sum())))
                print(part,'covered' if hidden else 'visible',counts,'cpu',sessions.nodes[0].cpu,flush=True)
    sessions.close()


def dance():
    """Optional offline DAVIS-17 experiment. Ground truth only scores the result."""
    from tests.compare3 import D, worker, infer, frame
    import torch, zipfile
    from unittest.mock import patch
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    sessions = worker.Sessions()
    original = worker.Tracker.tracked

    def drop(self, target, img, scores, *args):
        damaged = scores.copy()
        damaged[region] = 0
        return original(self, target, img, damaged, *args)

    with zipfile.ZipFile(D/'DAVIS.zip') as z, patch.object(worker.Tracker,'tracked',drop):
        for k, name in enumerate(('upper left','lower left','lower right')):
            counts = np.zeros(3, np.int64)
            for i in range(4):
                img, lab = frame(z,'dance-twirl',i)
                gt = lab == 1
                y, x = np.indices(gt.shape)
                region = [(x<382)&(y<150),(x<440)&(y>328),(x>455)&(y>317)][k]
                if not i:
                    # Same single reference click as compare3.run.
                    h,w = lab.shape
                    a,b = cv2.minMaxLoc(cv2.distanceTransform(gt.astype('uint8'),cv2.DIST_L2,5))[3]
                    point = f'+{round((a+.5)/w*1e6):06}{round((b+.5)/h*1e6):06}'.encode()
                m = infer(sessions,img,21248,point,i,seq=k)>127
                if i:
                    counts += [(m & region & gt).sum(), (region & gt).sum(), (m & region & ~gt).sum()]
            print(name,'correct, possible, outside',counts.tolist(),flush=True)
    sessions.close()


if __name__=='__main__':
    import sys
    if '--dance' in sys.argv:
        dance()
    else:
        run()
