"""Optional CPU detector for click-conditioned SAM boxes. Never downloads during use."""
from functools import lru_cache
from pathlib import Path
import torch,cv2
from app.runtime import HOME,valid,HIDDEN

NAME="ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
HASH="a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
PATH=HOME/"models"/NAME

def install():
    if valid(PATH,HASH):return
    import subprocess
    tmp=PATH.with_suffix(".partial")
    subprocess.run(["curl.exe","-fsSL","--max-time","180","https://download.pytorch.org/models/"+NAME,
                    "-o",str(tmp)],check=True,creationflags=HIDDEN)
    if not valid(tmp,HASH):raise ValueError("Detection checkpoint failed verification")
    tmp.replace(PATH)

@lru_cache(maxsize=1)
def detector():
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    if not valid(PATH,HASH):return None
    model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
    model.load_state_dict(torch.load(PATH,map_location="cpu",weights_only=True))
    return model.eval()

@torch.inference_mode()
def competing_object(rgb,scores,point):
    """Ask SAM to split an over-merged prediction only when two semantic boxes agree."""
    model=detector()
    if model is None:return None
    h,w=scores.shape
    x,y,_=point
    tensor=torch.from_numpy(cv2.resize(rgb,(320,320))).permute(2,0,1).float()/255
    output=model([tensor])[0]
    boxes=[(round(l*w/320),round(t*h/320),round(r*w/320),round(b*h/320),label,p)
           for (l,t,r,b),p,label in zip(output['boxes'].tolist(),output['scores'].tolist(),output['labels'].tolist())
           if p>=.32]
    def contains(box):
        l,t,r,b,*_=box
        return l<=x<r and t<=y<b
    target=next((box for box in boxes if box[-1]>.64 and contains(box)),None)
    if not target:return None
    l,t,r,b,label,_=target
    pad=max(2,round(min(r-l,b-t)*.055))
    left,top,right,bottom=max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,b+pad)
    mask=cv2.compare(scores,128,cv2.CMP_GE)
    area=cv2.countNonZero(mask)
    inside=cv2.countNonZero(mask[top:bottom,left:right])
    if area<64 or not .20*area<inside<.88*area:return None
    mask[top:bottom,left:right]=0
    for box in boxes:
        if box[4]==label or contains(box):continue
        u,v,s,d=box[:4]
        part=mask[v:d,u:s]
        if not part.size or cv2.countNonZero(part)<.68*(area-inside):continue
        distance=cv2.distanceTransform(part,cv2.DIST_L2,3)
        _,peak,_,(px,py)=cv2.minMaxLoc(distance)
        if peak>=3:return [left,top,right-1,bottom-1],[u+px,v+py,0]
    return None


@torch.inference_mode()
def subject_box(rgb,points,kind):
    positive=[(x,y) for x,y,add in points if add]
    if kind<2 or not positive:return None
    h,w=rgb.shape[:2]
    if kind==5:
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        detector_face=cv2.CascadeClassifier(str(Path(cv2.data.haarcascades)/"haarcascade_frontalface_default.xml"))
        if detector_face.empty():return None
        boxes=[([x,y,x+dx,y+dy],1.) for x,y,dx,dy in detector_face.detectMultiScale(gray,1.1,5)]
    else:
        model=detector()
        if model is None:return None
        tensor=torch.from_numpy(cv2.resize(rgb,(320,320))).permute(2,0,1).float()/255
        output=model([tensor])[0]
        labels={2:{1},3:set(range(16,26)),4:set(range(2,10))}[kind]
        boxes=[([b[0]*w/320,b[1]*h/320,b[2]*w/320,b[3]*h/320],p)
            for b,p,l in zip(output["boxes"].tolist(),output["scores"].tolist(),output["labels"].tolist())
            if p>=.35 and l in labels]
    candidates=[]
    for (x,y,r,b),score in boxes:
        if all(x<=u<=r and y<=v<=b for u,v in positive):
            candidates.append((score-.2*(r-x)*(b-y)/(w*h),[float(x),float(y),float(r),float(b)]))
    return max(candidates)[1] if candidates else None

if __name__=='__main__':install()
