"""Confidence-gated mask tracking and local edge refinement. RGB, top-down."""
from collections import deque
import cv2
import numpy as np
import torch


def choose_candidate(rgb,points,whole,part=False):
    """Rank SAM's simultaneous first-click hypotheses before it encodes memory."""
    gray=cv2.cvtColor(cv2.resize(rgb,(128,128)),cv2.COLOR_RGB2GRAY)
    edge=cv2.dilate(cv2.Canny(gray,35,90),np.ones((3,3),np.uint8))
    h,w=rgb.shape[:2]
    def rank(module,inputs,out):
        masks,iou,tokens,present=out
        if masks.shape[1]<2:return
        prob=torch.nn.functional.interpolate(masks.float(),(128,128),mode="bilinear",align_corners=False)[0]
        labels=(prob>0).byte().cpu().numpy()
        extra=[]
        largest=max(float(m.mean()) for m in labels)
        for mask in labels:
            boundary=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
            alignment=cv2.mean(edge,mask=boundary)[0]/255
            missed=np.mean([mask[min(127,int(128*y/h)),min(127,int(128*x/w))]!=label for x,y,label in points])
            area=mask.mean()
            score=.06*alignment-1.5*missed-.45*max(0.,area-.8)
            if part:
                # Prefer a well delineated nested garment over the whole
                # person. Suppress tiny patches such as buttons and logos.
                ratio=area/max(largest,1e-6)
                score+=.22*alignment-.6*ratio-.5*max(0,1-ratio/.12)
                if not area:score-=2
            elif whole:score+=.35*min(.75,np.sqrt(area))
            extra.append(score)
        return masks,iou+iou.new_tensor(extra)[None,:],tokens,present
    return rank


class Identity:
    def __init__(self):
        self.history=deque(maxlen=4)
        self.anchor=None
        self.previous=None
        self.confidence=100
        self.lost=0
        self.cut=False
        self.velocity=np.zeros(2)

    @staticmethod
    def describe(small,alpha):
        marked=cv2.compare(alpha,150,cv2.CMP_GE)
        m=cv2.moments(marked,True)
        if m['m00']<5:return None
        # Chrominance and luminance, independent of absolute position.
        lab=cv2.cvtColor(small,cv2.COLOR_RGB2Lab)
        hist=cv2.calcHist([lab],[0,1,2],marked,[5,10,10],[0,256,0,256,0,256])
        return hist.ravel()/m['m00'],np.array([m['m10'],m['m01']])/m['m00'],m['m00'],cv2.mean(alpha,mask=marked)[0]/255

    def evaluate(self,frame,rgb,scores,chatter=30,guard=50,recover=True):
        h,w=scores.shape
        scale=min(1.,192/max(w,h))
        shape=max(8,round(w*scale)),max(8,round(h*scale))
        small=cv2.resize(rgb,shape)
        gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
        alpha=cv2.resize(scores,shape)
        item=self.describe(small,alpha)
        prior=self.previous
        adjacent=prior is not None and abs(prior[0]-frame)==1
        if adjacent and frame and not self.lost and guard:
            # Suppress newly appearing islands far from the tracked silhouette.
            # A coherent fast move with no overlap is left to SAM's motion gate.
            if getattr(self,"spill_guard",False):
                from app.hybrid import reject_spill
                binary=cv2.compare(alpha,128,cv2.CMP_GE)
                previous=cv2.compare(prior[2],128,cv2.CMP_GE)
                if cv2.countNonZero(binary)>1.024*cv2.countNonZero(previous):
                    spill=reject_spill(binary,previous)
                    if spill is not None:
                        scores=scores.copy()
                        scores[cv2.resize(spill,(w,h),interpolation=cv2.INTER_NEAREST)!=0]=0
                        alpha[spill!=0]=0
                        item=self.describe(small,alpha)
            n,ids=cv2.connectedComponents((alpha>=128).astype(np.uint8))
            if n>2:
                margin=max(3,round(min(shape)*(.14-.0009*guard)))
                near=cv2.dilate(prior[2],np.ones((2*margin+1,)*2,np.uint8))
                keep=np.zeros(n,np.uint8)
                keep[ids[near>=128]]=255
                keep[0]=0
                if keep.any() and not keep[1:].all():
                    reject=cv2.dilate(((ids>0)&(keep[ids]==0)).astype(np.uint8),np.ones((3,3),np.uint8))
                    reject[keep[ids]>0]=0
                    scores=scores.copy()
                    scores[cv2.resize(reject,(w,h),interpolation=cv2.INTER_NEAREST)!=0]=0
                    alpha=cv2.resize(scores,shape)
                    item=self.describe(small,alpha)
        self.previous=frame,gray,alpha
        if not frame:
            self.anchor=item
            self.history.clear()
            self.velocity[:]=0
            self.lost=0
            self.cut=False
        if prior is not None and frame:
            change=cv2.absdiff(gray,prior[1])
            if cv2.mean(change)[0]>62 and (change>40).mean()>.72:
                self.cut=True
        if self.cut and recover:
            self.confidence=0
            return np.zeros_like(scores)
        if item is None:
            self.lost+=1
            self.confidence=0
            return scores
        hist,pos,area,certainty=item
        trusted=[self.anchor] if self.anchor else []
        trusted.extend(self.history)
        match=max((float(np.sqrt(hist*old[0]).sum()) for old in trusted),default=1.)
        consistency=1.
        overlap=1.
        if self.history and adjacent:
            before=self.history[-1]
            distance=np.linalg.norm(pos-before[1]-self.velocity)
            consistency=np.exp(-distance/max(6.,np.sqrt(area))) * min(area/before[2],before[2]/area)**.5
            if chatter and not self.lost and consistency>.45 and not self.cut:
                # Estimate optical flow only over a small proxy. Never blend through
                # a rejected motion estimate, scene change or disappearance.
                flow=cv2.calcOpticalFlowFarneback(gray,prior[1],None,.5,2,11,2,5,1.1,0)
                coords=flow+np.indices(gray.shape,np.float32)[::-1].transpose(1,2,0)
                aligned=cv2.remap(prior[2],coords,None,cv2.INTER_LINEAR)
                overlap=float(np.sum((alpha>=128)&(aligned>=128))/max(1,np.sum((alpha>=128)|(aligned>=128))))
                if overlap>.68:
                    # Reject unreliable boundary matches by round trip consistency.
                    reverse=cv2.calcOpticalFlowFarneback(prior[1],gray,None,.5,2,11,2,5,1.1,0)
                    cycle=flow+cv2.remap(reverse,coords,None,cv2.INTER_LINEAR)
                    error=cv2.absdiff(gray,cv2.remap(prior[1],coords,None,cv2.INTER_LINEAR))
                    weight=(chatter/100)*np.maximum(0.,1.-error.astype('float32')/26)
                    weight*=np.clip(1.-cv2.magnitude(cycle[:,:,0],cycle[:,:,1])/2.,0,1)
                    weight*=np.maximum(0.,1.-np.abs(alpha.astype('float32')-128)/90)
                    delta=weight*(aligned.astype('float32')-alpha)
                    scores=cv2.add(scores,cv2.resize(delta,(w,h)),dtype=cv2.CV_8U)
            if consistency>.55:self.velocity=.65*self.velocity+.35*(pos-before[1])
        confidence=.30*certainty+.34*match+.20*consistency+.16*overlap
        if frame and self.anchor and area < .12*self.anchor[2]:
            # A tiny visible fragment can classify confidently while most of the
            # subject is gone. Keep that fragment but flag it and stop flow.
            confidence=min(confidence,.42+.24*area/(.12*self.anchor[2]))
        self.confidence=int(np.clip(100*confidence,0,100))
        reject=(match<.24*guard/50 and (self.lost or consistency<.45 or match<.10))
        if frame and recover and reject:
            self.confidence=min(25,self.confidence)
            self.lost+=1
            return np.zeros_like(scores)
        if not frame or (confidence>.70 and match>.4):
            self.history.append(item)
        self.lost=0
        return scores


def local_tolerance(scores,rgb,points,strength,reject,tolerance):
    """Adjust uncertain pixels using local chroma, texture and anchor prompts."""
    h,w=scores.shape
    result=scores.copy()
    # Keep the working set bounded even on UHD shots. Include the blur halo.
    for y in range(0,h,256):
        for x in range(0,w,256):
            patch=scores[y:y+256,x:x+256]
            if not np.any((patch>1)&(patch<254)):continue
            top,left=max(0,y-8),max(0,x-8)
            roi=np.s_[top:y+264,left:x+264]
            a=scores[roi].astype('float32')/255
            lab=cv2.cvtColor(rgb[roi],cv2.COLOR_RGB2Lab).astype('float32')
            weight=a*a
            denom=np.maximum(.01,cv2.blur(weight,(11,11)))
            def deviation(channel):
                return np.abs(channel-cv2.blur(weight*channel,(11,11))/denom)
            luma,u,v=cv2.split(lab)
            texture=cv2.absdiff(luma,cv2.blur(luma,(5,5)))
            distance=(deviation(luma)+1.5*(deviation(u)+deviation(v))+.65*deviation(texture))
            support=1-np.minimum(1,distance/56)
            bias=(support-.5)*1.6-(reject-50)/60+(tolerance-50)*.008
            if points:
                # Local signed influence falls to zero outside a prompt's radius.
                r=max(6,round(min(w,h)*.045))
                for px,py,add in points:
                    cx,cy=int(px)-left,int(py)-top
                    x1,x2=max(0,cx-r),min(a.shape[1],cx+r+1)
                    y1,y2=max(0,cy-r),min(a.shape[0],cy+r+1)
                    if x2<=x1 or y2<=y1:continue
                    dy,dx=np.ogrid[y1-cy:y2-cy,x1-cx:x2-cx]
                    bias[y1:y2,x1:x2]+=(1 if add else -1)*np.maximum(0,1-(dx*dx+dy*dy)/(r*r))
            adjusted=255*a+strength*a*(1-a)*np.clip(bias,-1.5,1.5)
            result[y:y+256,x:x+256]=adjusted[y-top:y-top+patch.shape[0],x-left:x-left+patch.shape[1]].clip(0,255).round().astype('uint8')
    return result


def refine_band(alpha,rgb,scores,radius,detail,sharp,hair,background,edge_tol,blur):
    """Refine only trimap tiles near ambiguous edges using a local linear guide."""
    h,w=alpha.shape
    radius=max(1,min(32,radius))
    fg=cv2.compare(alpha,128,cv2.CMP_GE)
    band=cv2.morphologyEx(fg,cv2.MORPH_GRADIENT,np.ones((2*radius+1,)*2,np.uint8))
    if not band.any():return alpha
    result=alpha.copy()
    for y in range(0,h,256):
        for x in range(0,w,256):
            tile=band[y:y+256,x:x+256]
            if not cv2.countNonZero(tile):continue
            top,left=max(0,y-2*radius),max(0,x-2*radius)
            roi=np.s_[top:y+256+2*radius,left:x+256+2*radius]
            inside=np.s_[y-top:y-top+tile.shape[0],x-left:x-left+tile.shape[1]]
            guide=cv2.cvtColor(rgb[roi],cv2.COLOR_RGB2GRAY).astype('float32')/255
            a=alpha[roi].astype('float32')
            def mean(z):return cv2.blur(z,(radius*2+1,)*2)
            mu=mean(guide)
            avg=mean(a)
            var=mean(guide*guide)-mu*mu
            slope=(mean(guide*a)-mu*avg)/(var.clip(0)+(.0006 if hair else .003))
            local=mean(slope)*guide+mean(avg-mu*slope)
            soft=scores[roi].astype('float32')
            # Favor evidence near the actual edge, suppress unconstrained spill.
            amount=np.clip(detail/100+hair*.16,0,1)
            fraction=(.08+.28*blur/100)
            matte=a*(1-amount)+amount*((1-fraction)*local+fraction*soft)
            matte+=(edge_tol-50)*.8-(background-50)*.55*(1-soft/255)
            matte=(matte-127.5)*(1+sharp/100)+127.5
            dst=result[y:y+256,x:x+256]
            np.copyto(dst,matte[inside].clip(0,255).astype('uint8'),where=tile!=0)
    return result


def snap_corners(alpha,rgb,size,soft=False):
    """Fit the narrow silhouette band to confident, high-contrast RGB edges."""
    h,w=alpha.shape
    r=max(2,min(10,round(3*max(h,w)/size)))
    binary=cv2.compare(alpha,128,cv2.CMP_GE)
    kernel=np.ones((2*r+1,)*2,np.uint8)
    band=cv2.morphologyEx(binary,cv2.MORPH_GRADIENT,kernel)
    result=alpha.copy()
    for y in range(0,h,256):
        for x in range(0,w,256):
            yy,xx=np.nonzero(band[y:y+256,x:x+256])
            if not len(xx):continue
            yy+=y;xx+=x
            top,left=max(0,y-3*r),max(0,x-3*r)
            roi=np.s_[top:y+256+3*r,left:x+256+3*r]
            pos=yy-top,xx-left
            image=rgb[roi].astype(np.float32)
            def side(level):
                core=cv2.erode((binary[roi]==level).astype(np.float32),kernel)
                window=(6*r+1,)*2
                mass=cv2.blur(core,window)[pos]
                mean=cv2.blur(image*core[:,:,None],window)[pos]/np.maximum(.001,mass[:,None])
                return mean,mass
            fg,a=side(255);bg,b=side(0)
            vec=fg-bg
            contrast=(vec*vec).sum(1)
            color=image[pos]
            mix=np.clip(((color-bg)*vec).sum(1)/np.maximum(1,contrast),0,1)
            error=((color-bg-mix[:,None]*vec)**2).sum(1)
            reliable=(a>.04)&(b>.04)&(contrast>11000)&(error<900)
            strength=np.clip((contrast-11000)/18000,0,1)*reliable*(.45 if soft else .98)
            old=alpha[yy,xx].astype(np.float32)
            result[yy,xx]=np.round(old+strength*(255*mix-old)).clip(0,255).astype(np.uint8)
    return result


def prompt_components(alpha,points):
    """Keep only silhouettes touched by positive prompts, including soft rims."""
    if not points:return alpha
    binary=cv2.compare(alpha,128,cv2.CMP_GE)
    count,ids=cv2.connectedComponents(binary,connectivity=8)
    if count<=2:return alpha
    keep=np.zeros(count,np.uint8)
    h,w=alpha.shape
    for x,y,add in points:
        if not add:continue
        x,y=int(x),int(y)
        idx=ids[y,x]
        if not idx:
            region=ids[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)]
            if region.any():idx=np.bincount(region.ravel())[1:].argmax()+1
        keep[idx]=255
    keep[0]=0
    if not keep.any():return np.zeros_like(alpha)
    rim=cv2.dilate(keep[ids],np.ones((5,5),np.uint8))
    return np.where((rim!=0)&((ids==0)|(keep[ids]!=0)),alpha,0).astype(np.uint8)


def subtract_click(prior,prediction,points,rgb):
    """Only erase connected pixels near the newest negative prompt."""
    x,y=map(int,points[-1][:2])
    h,w=prior.shape
    result=prior.copy()
    if not prior[y,x]:return result
    anchors=[(int(u),int(v)) for u,v,add in points[:-1] if add and (int(u),int(v))!=(x,y)]
    # Include translucent fringes. A threshold crossing alone can leave 49%
    # opacity after a successful removal. Never copy new foreground from SAM.
    removed=((prior>0)&(prediction<128)&(prediction<prior)).astype(np.uint8)
    if removed[y,x]:
        cv2.floodFill(removed,None,(x,y),2,flags=4)
        cut=removed==2
        if not any(cut[v,u] for u,v in anchors):
            result[cut]=0
            return result

    # If SAM ignored the point, first check for a detached piece of matte.
    # Only erase a whole island when another foreground anchor survives.
    if prior[y,x]>=128 and anchors:
        islands=(prior>=128).astype(np.uint8)
        cv2.floodFill(islands,None,(x,y),2,flags=4)
        if not any(islands[v,u]==2 for u,v in anchors) and any(islands[v,u]==1 for u,v in anchors):
            # Include the island's antialiased rim without crossing into another core.
            rim=cv2.dilate((islands==2).astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)
            result[(rim!=0)&(islands!=1)]=0
            return result

    # Follow closed contours, including large enclosed gaps. An open contour
    # reaching the search boundary gets a bounded cut instead of a flood.
    radius=max(12,min(128,round(min(w,h)*.09)))
    left,top=max(0,x-radius),max(0,y-radius)
    roi=np.s_[top:y+radius+1,left:x+radius+1]
    local=result[roi]
    walls=cv2.Canny(rgb[roi],32,82) if rgb is not None else np.zeros_like(local)
    region=((local>0)&(walls==0)).astype(np.uint8)
    sx,sy=x-left,y-top
    region[sy,sx]=1
    cv2.floodFill(region,None,(sx,sy),2,flags=4)
    patch=region==2
    nearby=[(u-left,v-top) for u,v in anchors
            if 0<=u-left<local.shape[1] and 0<=v-top<local.shape[0]]
    if (patch[0].any() or patch[-1].any() or patch[:,0].any() or patch[:,-1].any()
            or any(patch[v,u] for u,v in nearby)):
        yy,xx=np.ogrid[:local.shape[0],:local.shape[1]]
        distance=(xx-sx)**2+(yy-sy)**2
        patch&=distance<=max(3,radius//5)**2
        for u,v in nearby:
            if (u-sx)**2+(v-sy)**2<=(2*max(3,radius//5))**2:
                patch&=distance<(xx-u)**2+(yy-v)**2
    local[patch]=0
    return result


def trace_channels(alpha,rgb,cell,strength,points):
    """Follow open background channels through thin transverse bridges."""
    binary=cv2.compare(alpha,128,cv2.CMP_GE)
    width=max(3,round(cell*(1.5+strength*.045)))
    # A bridge has open space on opposite sides. Only inspect such strips.
    strips=cv2.subtract(binary,cv2.morphologyEx(binary,cv2.MORPH_OPEN,
                        np.ones((2*width+1,2*width+1),np.uint8)))
    if not cv2.countNonZero(strips):return alpha
    x,y,w,h=cv2.boundingRect(strips)
    x0,y0=max(0,x-width),max(0,y-width)
    roi=np.s_[y0:y+h+width,x0:x+w+width]
    edges=cv2.Canny(rgb[roi],25,65)
    # Seal one-pixel breaks in a real outline before tracing the background.
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,ids=cv2.connectedComponents(cv2.bitwise_not(edges),connectivity=4)
    total=np.bincount(ids.ravel(),minlength=count)
    bg=np.bincount(ids[binary[roi]==0],minlength=count)
    outside=(bg>.85*total)&(bg>width)
    outside[0]=False
    for u,v,add in points:
        i,j=int(v)-y0,int(u)-x0
        if add and 0<=i<ids.shape[0] and 0<=j<ids.shape[1]:outside[ids[i,j]]=False
    # Keep real fingers even if their outline has a gap. Require opposing
    # image boundaries along at least one axis within a narrow corridor.
    def paired(src):
        k=np.ones((1,2*width+1),np.uint8)
        return cv2.bitwise_and(cv2.dilate(src,k,anchor=(0,0)),
                               cv2.dilate(src,k,anchor=(2*width,0)))
    between=cv2.bitwise_or(paired(edges),paired(edges.T).T)
    alpha[roi][outside[ids]&(strips[roi]!=0)&(between!=0)]=0
    return alpha


def separate_details(alpha,rgb,scores,size,strength,points=()):
    """Recover narrow channels connected to visible background and thin
    protrusions attached to the selected subject. Never fill a disconnected
    island solely because its color matches the subject."""
    if not strength:return alpha
    h,w=alpha.shape
    cell=max(2,min(14,round(4*max(h,w)/size)))
    reach=min(112,round((4+strength*.21)*cell))
    binary=cv2.compare(alpha,128,cv2.CMP_GE)
    if cv2.countNonZero(binary) in (0,h*w):return alpha
    # Estimate colors on a reduced grid, then test individual source pixels.
    step=max(2,cell//2)
    shape=(max(1,w//step),max(1,h//step))
    color=cv2.resize(rgb,shape,interpolation=cv2.INTER_AREA).astype(np.float32)
    seed=cv2.resize(binary,shape,interpolation=cv2.INTER_AREA)
    k=2*max(1,cell//step)+1
    kernel=np.ones((k,k),np.uint8)
    window=(2*(reach//step)+1,)*2
    def model(inverse):
        core=cv2.erode((inverse>235).astype(np.float32),kernel)
        mass=cv2.blur(core,window)
        mean=cv2.blur(color*core[:,:,None],window)/np.maximum(.001,mass[:,:,None])
        return mean,mass
    fg,a=model(seed);bg,b=model(255-seed)
    diff=((fg-bg)**2).sum(2)
    valid=(a>.025)&(b>.025)&(diff>(85-.55*strength)**2)
    result=alpha.copy()
    # Work in the union of valid color neighborhoods. Use native SIMD image
    # operations to avoid expanding all pixel coordinates into float arrays.
    valid=valid.astype(np.uint8)*255
    x,y,cw,ch=cv2.boundingRect(valid)
    if not cw:return alpha
    def plane(m):
        return cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST)[roi]
    roi=np.s_[y*h//shape[1]:min(h,(y+ch)*h//shape[1]+1),
              x*w//shape[0]:min(w,(x+cw)*w//shape[0]+1)]
    def distance(mean):
        d=cv2.absdiff(rgb[roi],plane(cv2.convertScaleAbs(mean)))
        return cv2.transform(d,np.array([[.333,.333,.334]],np.float32))
    df,db=distance(fg),distance(bg)
    limit=plane(np.minimum(43,np.sqrt(diff)*(.12+.001*strength)).astype(np.uint8))
    ok=plane(valid)
    width=2*max(2,round(cell*(1+strength*.016)))+1
    for level,near,far in ((0,db,df),(255,df,db)):
        candidate=cv2.bitwise_and(ok,cv2.compare(near,limit,cv2.CMP_LT))
        candidate=cv2.bitwise_and(candidate,cv2.compare(cv2.add(near,near),far,cv2.CMP_LT))
        opposite=cv2.compare(binary[roi],level,cv2.CMP_NE)
        if not cv2.countNonZero(cv2.bitwise_and(candidate,opposite)):continue
        thick=cv2.morphologyEx(candidate,cv2.MORPH_OPEN,np.ones((width,width),np.uint8))
        changed=cv2.bitwise_and(cv2.subtract(candidate,thick),opposite)
        if not cv2.countNonZero(changed):continue
        count,ids=cv2.connectedComponents(candidate,connectivity=8)
        certain=cv2.compare(scores[roi],180 if level else 75,cv2.CMP_GT if level else cv2.CMP_LT)
        anchored=np.zeros(count,bool)
        anchored[ids[cv2.bitwise_and(certain,cv2.bitwise_not(opposite))!=0]]=True
        anchored[0]=False
        for px,py,add in points:
            if bool(add)!=bool(level):
                cv2.circle(changed,(int(px)-roi[1].start,int(py)-roi[0].start),max(1,cell//2),0,-1)
        iy,ix=np.nonzero(changed)
        keep=anchored[ids[iy,ix]]
        result[roi][iy[keep],ix[keep]]=level
    return trace_channels(result,rgb,cell,strength,points)


def cleanup(alpha,points,minimum,holes,black,white):
    if minimum or holes:
        binary=cv2.compare(alpha,128,cv2.CMP_GE)
        for level,limit in ((255,minimum),(0,holes)):
            if not limit:continue
            _,lab,stats,_=cv2.connectedComponentsWithStats((binary==level).astype('uint8'),8)
            edit=stats[:,cv2.CC_STAT_AREA]<=limit
            edit[0]=False
            if not level:
                for side in [lab[0],lab[-1],lab[:,0],lab[:,-1]]:edit[side]=False
            for x,y,add in points:
                if bool(level)==bool(add):edit[lab[int(y),int(x)]]=False
            alpha[edit[lab]]=255-level
    if black or white:
        lo=black*1.2
        hi=255-white*1.2
        lut=((np.arange(256)-lo)*255/(hi-lo)).clip(0,255).astype(np.uint8)
        alpha=cv2.LUT(alpha,lut)
    return alpha
