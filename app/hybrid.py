"""Magic Larp 3.0. One encoder, guarded video memory and local re-segmentation."""
from collections import deque
import cv2
import numpy as np
import torch
from torch.nn import functional as F

MODELS=(None,'Tiny','Small','Base Plus','Large')


def decode(code):
    # High bits are an extension of the old resolution field, not pixel sizes.
    flags,size=divmod(code,2048)
    if size not in (384,512,768,1024) or flags and (flags&7 not in range(1,5) or flags>28):
        raise ValueError('Invalid model or quality')
    return MODELS[flags&7],size,flags>>3


def _iou(a,b):
    overlap=cv2.countNonZero(cv2.bitwise_and(a,b))
    return overlap/max(1,cv2.countNonZero(a)+cv2.countNonZero(b)-overlap)


def _small_mask(a):
    return cv2.compare(a,128,cv2.CMP_GE)


def _descriptor(features,alpha):
    if features is None:return None
    h,w=features.shape[-2:]
    weight=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_AREA)
    fg=torch.from_numpy(weight).to(features.device).float().div_(255)
    bg=(F.max_pool2d(fg[None,None],7,1,3)[0,0]-fg).clamp_min_(0)
    def pool(mask):
        return (features*mask).sum((1,2))/mask.sum().clamp_min(.01)
    return F.normalize(pool(fg)-.6*pool(bg),dim=0)


def _motion(old,gray,mask):
    """Fit camera and subject similarities independently with cycle-checked tracks."""
    features=cv2.goodFeaturesToTrack(old,210,.005,4)
    if features is None or len(features)<5:return None,0
    q,ok,_=cv2.calcOpticalFlowPyrLK(old,gray,features,None,winSize=(17,17),maxLevel=3)
    back,rev,_=cv2.calcOpticalFlowPyrLK(gray,old,q,None,winSize=(17,17),maxLevel=3)
    valid=(ok[:,0]&rev[:,0]).astype(bool)&(np.linalg.norm(back-features,axis=2)[:,0]<1.35)
    x,y=features[:,0].astype(int).T
    inside=cv2.dilate(mask,None,iterations=3)[y,x]!=0
    for sel in (valid&inside,valid&~inside):
        if sel.sum()<4:continue
        mat,good=cv2.estimateAffinePartial2D(features[sel],q[sel],method=cv2.RANSAC,
                                            ransacReprojThreshold=2.2,maxIters=180)
        if mat is not None and .68<np.linalg.norm(mat[:,0])<1.45 and good.sum()>=4:
            return mat,float(good.mean())
    return None,0


class PartRecovery:
    """Find a lost projection of a still-visible subject. Flow only locates prompts.
    A new SAM segmentation of the current frame supplies every added pixel.
    """
    def __init__(self):
        self.previous = None
        self.flow = None
        self.grid = None

    def update(self, frame, rgb, scores, query):
        h, w = scores.shape
        scale = min(1., 448 / max(w, h))
        shape = round(w * scale), round(h * scale)
        prior = self.previous
        self.previous = None
        if min(shape) < 48:
            return scores
        image = cv2.resize(rgb, shape)
        alpha = cv2.resize(scores, shape, interpolation=cv2.INTER_AREA)
        if frame and prior and abs(frame - prior[0]) == 1 and prior[2].shape == alpha.shape:
            result = self._recover(prior[1], prior[2], image, alpha, rgb, scores, query)
            from app.gaps import track_opening
            result = track_opening(prior[1],prior[2],image,alpha,rgb,result,query)
            if result is not scores:
                scores = result
                alpha = cv2.resize(scores, shape, interpolation=cv2.INTER_AREA)
        self.previous = (frame, image, alpha)
        return scores

    @staticmethod
    def _digits(missing, mask, stable, depth):
        """Find narrow, locally supported losses attached to the same palm."""
        # A 5x5 erosion wipes out narrow fingers. Split at the wrist instead
        # of closing the gaps between adjacent fingers.
        n, ids, stats, _ = cv2.connectedComponentsWithStats(missing)
        support = np.bincount(ids[stable], minlength=n)
        near = cv2.dilate(mask, None, iterations=2)
        contact = np.bincount(ids[near != 0], minlength=n)
        tips = []
        for j in np.flatnonzero((stats[:,4]>=14) & (stats[:,4]<=420) &
                                (support>=.78*stats[:,4]) & (contact>=2)):
            if not j:
                continue
            x,y,w,h,count = stats[j]
            roi = np.s_[y:y+h,x:x+w]
            local = (ids[roi] == j) & stable[roi]
            length, tip = cv2.minMaxLoc(depth[roi], mask=local.astype(np.uint8))[1::2]
            if length < max(6., 1.12*np.sqrt(count)) or contact[j] > .36*count:
                continue
            # Require interior pixels along the projection. A shifting edge
            # or a single line of noise isn't enough to request another mask.
            thick = cv2.erode(local.astype(np.uint8), None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if cv2.countNonZero(thick) >= 3:
                tips.append((length, int(j), int(x+tip[0]), int(y+tip[1])))
        if not tips:
            return None
        tips.sort(reverse=True)
        _, _, u, v = tips[0]
        group = [j for _, j, x, y in tips if np.hypot(x-u,y-v)<=34][:5]
        return [cv2.compare(ids, j, cv2.CMP_EQ) for j in group]

    def _recover(self, old, before, image, alpha, rgb, scores, query):
        mask = _small_mask(alpha)
        prior = cv2.compare(before, 177, cv2.CMP_GE)
        area = cv2.countNonZero(prior)
        minimum = max(18, round(.002 * area))
        # Skip stable masks and isolated edge chatter before computing motion.
        if area < 90 or cv2.countNonZero(mask) < .39 * area:
            return scores
        if cv2.countNonZero(cv2.subtract(prior, cv2.dilate(mask, None, iterations=2))) < min(14, minimum):
            return scores
        if self.grid is None or self.grid.shape[:2] != mask.shape:
            self.grid = np.indices(mask.shape, np.float32)[::-1].transpose(1, 2, 0).copy()
            self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        last = cv2.cvtColor(old, cv2.COLOR_RGB2GRAY)
        back = self.flow.calc(gray, last, None)
        coords = self.grid + back
        projected = cv2.remap(prior, coords, None, cv2.INTER_NEAREST)
        if _iou(projected, mask) < .48:
            return scores
        missing = cv2.subtract(projected, mask)
        core = cv2.erode(missing, None, iterations=2)
        if cv2.countNonZero(core) < minimum and cv2.countNonZero(
                cv2.subtract(missing, cv2.dilate(mask,None,iterations=4))) < 8:
            return scores
        # Independently moving hands need local correspondences. Reject covered
        # pixels, aperture errors, and motion that fails the round trip.
        forward = self.flow.calc(last, gray, None)
        cycle = back + cv2.remap(forward, coords, None, cv2.INTER_LINEAR)
        err = cv2.magnitude(cycle[:, :, 0], cycle[:, :, 1])
        change = cv2.absdiff(image, cv2.remap(old, coords, None, cv2.INTER_LINEAR))
        stable = (err < 1.8) & (change.max(axis=2) < 33)
        if cv2.countNonZero(projected * stable) < .55 * area:
            return scores
        # Keep the shape intact while measuring support. Cutting it at each
        # unreliable flow vector can split a moving arm at the elbow.
        # A sharp contrast at a cuff can interrupt optical flow for a row
        # or two. Bridge only within the projected shape for prompt placement.
        opened = cv2.morphologyEx(missing, cv2.MORPH_OPEN, None)
        joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, None, iterations=2)
        branch = cv2.subtract(cv2.min(joined, cv2.dilate(projected, None)), mask)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(branch)
        near = cv2.dilate(mask, None, iterations=2)
        counts = np.bincount(labels[(core != 0) & stable], minlength=n)
        support = np.bincount(labels[stable], minlength=n)
        contact = np.bincount(labels[near != 0], minlength=n)
        candidates = [k for k in range(1, n) if counts[k] >= minimum
                      and contact[k] >= 4 and stats[k, 4] <= .45 * area
                      and support[k] >= .60 * stats[k, 4]]
        digits = None
        # A broad seam shrinking at the boundary of a second person is
        # ambiguous. Prefer projections extending out from a narrow joint.
        depth = cv2.distanceTransform(255-mask, cv2.DIST_L2, 5)
        for k in sorted(candidates, key=lambda j: -counts[j]):
            x, y, a, b, size = map(int, stats[k])
            patch = np.s_[y:y+b, x:x+a]
            extent = cv2.minMaxLoc(depth[patch], mask=(labels[patch] == k).astype(np.uint8))[1]
            if extent >= .96 * np.sqrt(size) and contact[k] < .30 * size:
                break
        else:
            digits = self._digits(missing, mask, stable, depth)
            if not digits:
                return scores
        if digits:
            piece = np.maximum.reduce(digits)
            x,y,a,b = cv2.boundingRect(piece)
            size = cv2.countNonZero(piece)
            extent = cv2.minMaxLoc(depth, mask=piece)[1]
        else:
            piece = cv2.compare(labels, int(k), cv2.CMP_EQ)
        # A fresh crop with a positive point deep in the lost part and a
        # second on the retained subject. Keep unrelated objects out of it.
        pad = max(18, round(max(a, b) * .72))
        sy, sx = np.array(scores.shape) / np.array(mask.shape)
        l, t = max(0, round((x-pad)*sx)), max(0, round((y-pad)*sy))
        r, d = min(scores.shape[1], round((x+a+pad)*sx)), min(scores.shape[0], round((y+b+pad)*sy))
        roi = np.s_[t:d, l:r]
        base = _small_mask(scores[roi])
        inside = cv2.distanceTransform(piece, cv2.DIST_L2, 3)
        def prompt(weights):
            u, v = cv2.minMaxLoc(weights)[3]
            return int((u+.5)*sx)-l, int((v+.5)*sy)-t
        inside[~stable] = 0
        px, py = prompt(inside)
        if base[py, px] or not cv2.countNonZero(base):
            return scores
        inset = cv2.distanceTransform(cv2.copyMakeBorder(base,1,1,1,1,cv2.BORDER_CONSTANT),cv2.DIST_L2,3)[1:-1,1:-1]
        bx, by = cv2.minMaxLoc(inset)[3]
        clicks = [[px, py, 1], [bx, by, 1]]
        # Clothing often ends before a hand or shoe. Include an interior
        # landmark near the tip even if the sleeve is the widest part.
        ex, ey = prompt(depth * np.sqrt(inside))
        if not base[ey, ex] and np.hypot((ex-px)/sx, (ey-py)/sy) > .25 * extent:
            clicks.append([ex, ey, 1])
        if digits:
            for digit in digits:
                tx,ty = prompt(np.where(digit != 0, depth * inside, 0))
                if not base[ty,tx] and [tx,ty,1] not in clicks:
                    clicks.append([tx,ty,1])
        part = query(rgb[roi], dict(points=clicks))
        # Never paste the earlier silhouette or accept an unrelated island.
        _, ids = cv2.connectedComponents(_small_mask(part))
        island = ids[py, px]
        if not island:
            return scores
        fresh = (ids == island) & (base == 0)
        allowed = cv2.dilate(piece, None, iterations=2)
        if digits:
            # Keep the negative space between fingers even when SAM
            # predicts a mitten in the magnified crop.
            # Flow can miss the last finger of a group by a pixel. Allow
            # adjacent projections only with their own stable motion support.
            nearby = cv2.dilate(piece, None, iterations=10)
            supported = cv2.min(missing, nearby)
            supported[~stable] = 0
            allowed = cv2.min(cv2.dilate(supported, None), cv2.dilate(projected, None))
        # Small unsupported seams are fine when SAM agrees, but stop at
        # larger occluded sections even when the visible half is confident.
        if not digits:
            allowed = cv2.min(allowed, cv2.dilate(cv2.min(piece, stable.astype(np.uint8)*255), None, iterations=4))
        transform = np.array([[sx, 0., .5*sx-.5-l], [0., sy, .5*sy-.5-t]])
        allowed = cv2.warpAffine(allowed, transform, (r-l,d-t), flags=cv2.INTER_NEAREST)
        add = fresh & (allowed != 0)
        if digits:
            # Never connect two different fingers across a projected slot.
            # If the new crop merged them, restrict the join to the old support.
            projected_roi = cv2.warpAffine(missing, transform, (r-l,d-t), flags=cv2.INTER_NEAREST)
            n, groups = cv2.connectedComponents(add.astype(np.uint8))
            _, seeds = cv2.connectedComponents(projected_roi)
            pairs = np.unique(np.stack((groups[add], seeds[add]), axis=1), axis=0)
            merged = np.bincount(pairs[pairs[:,1]!=0,0], minlength=n)>1
            add[merged[groups] & (projected_roi==0)] = False
        added = np.count_nonzero(add)
        if added < .58 * size * sx * sy or added < .67 * np.count_nonzero(fresh):
            return scores
        # Check connectivity again after clipping to the motion envelope.
        _, ids = cv2.connectedComponents(cv2.bitwise_or(base, add.astype(np.uint8)))
        if not ids[py, px] or not np.any((ids == ids[py, px]) & (base != 0)):
            return scores
        add &= ids == ids[py, px]
        result = scores.copy()
        result[roi][add] = part[add]
        return result


class Memory:
    """Per-stream state. Keep the first prompt immutable, never share references across nodes."""
    def __init__(self,level,options):
        self.level=level
        self.chatter,self.guard,self.recover,self.adaptive=options[:4]
        self.threshold=options[18]
        self.previous=None
        self.anchor=None
        self.prototypes=deque(maxlen=4)
        self.trusted=deque(maxlen=2)
        self.confidence=100
        self.lost=0
        self.cut=False
        self.features=None
        self.pending=None
        self.warp=None
        self.epoch=-1
        self.last_detail=-100
        self.box=None
        self.reliable=False
        self.blocked=False

    def observe(self,state,index):
        """Called before the predictor yields, after the frame has been encoded."""
        cached=state['cached_features'].get(index)
        self.features=cached[1]['vision_features'][0].float() if cached else None
        self.pending=(state['output_dict_per_obj'][0],index)

    def _commit(self,accepted,match):
        if self.pending is None:return
        outputs,i=self.pending
        self.pending=None
        frames=outputs['non_cond_frame_outputs']
        if i and not accepted:
            # This is the actual SAM attention bank, not just our local history.
            frames.pop(i,None)
        elif i and i in frames and i-self.epoch>=12 and match>.64 and self.level:
            # Promote at most two non-adjacent, verified views. They survive the
            # regular rolling window. The original reference at 0 never expires.
            cond=outputs['cond_frame_outputs']
            if len(self.trusted)==2:cond.pop(self.trusted[0],None)
            cond[i]=frames.pop(i)
            self.trusted.append(i)
            self.epoch=i

    def evaluate(self,frame,rgb,scores,*_,repair=None):
        h,w=scores.shape
        k=min(1.,384/max(h,w))
        shape=(max(8,round(w*k)),max(8,round(h*k)))
        gray=cv2.cvtColor(cv2.resize(rgb,shape),cv2.COLOR_RGB2GRAY)
        alpha=cv2.resize(scores,shape,interpolation=cv2.INTER_AREA)
        mask=_small_mask(alpha)
        prev=self.previous
        self.warp=None
        self.reliable=False
        self.cut=False
        self.box=None
        overlap=1.
        ratio=1.
        if frame and prev is not None and abs(prev[0]-frame)<=4:
            _,old,oldalpha=prev
            prior=_small_mask(oldalpha)
            motion,inliers=_motion(old,gray,prior)
            if motion is not None:
                oldalpha=cv2.warpAffine(oldalpha,motion,shape)
                old=cv2.warpAffine(old,motion,shape,borderMode=cv2.BORDER_REPLICATE)
            diff=cv2.absdiff(old,gray)
            self.cut=bool((diff>42).mean()>.71 and diff.mean()>62 and inliers<.5)
            prior=_small_mask(oldalpha)
            ratio=cv2.countNonZero(mask)/max(1,cv2.countNonZero(prior))
            # Gate detached islands by motion, independently of their colour.
            if self.guard and not self.cut:
                n,labels=cv2.connectedComponents(mask)
                if n>2:
                    near=cv2.dilate(prior,None,iterations=max(5,round(22-self.guard*.13)))
                    keep=np.zeros(n,np.uint8)
                    keep[labels[near>0]]=1
                    keep[0]=0
                    if keep.any() and not keep[1:].all():
                        bad=(mask>0)&(keep[labels]==0)
                        outside=cv2.resize(bad.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
                        scores=scores.copy()
                        scores[outside!=0]=0
                        alpha[bad]=0
                        mask[bad]=0
            # A new region can be attached along a wide seam, e.g. an arm
            # passing a cabinet. Test its actual motion against the previous
            # visible background, even when the subject shrinks elsewhere.
            if self.guard and not self.cut and abs(frame-prev[0])==1:
                leak=stationary_spill(mask,prior,gray,prev[1],_small_mask(prev[2]))
                if leak is not None:
                    scores=scores.copy()
                    scores[cv2.resize(leak,(w,h),interpolation=cv2.INTER_NEAREST)!=0]=0
                    alpha[leak!=0]=0
                    mask[leak!=0]=0
                    self._commit(False,0)
            if self.guard and not self.cut and ratio>1.024:
                spill=reject_spill(mask,prior)
                if spill is not None:
                    scores=scores.copy()
                    scores[cv2.resize(spill,(w,h),interpolation=cv2.INTER_NEAREST)!=0]=0
                    alpha[spill!=0]=0
                    mask[spill!=0]=0
                    # SAM internally encoded the original leak. Exclude this
                    # frame from attention even if the repaired output looks good.
                    self._commit(False,0)
            overlap=_iou(prior,mask)
            self.reliable=inliers>.50 and overlap>.45 and not self.cut
            if self.reliable:
                self.warp=oldalpha
                if self.chatter:
                    # Compensate the previous edge only where both views agree.
                    weight=(self.chatter*.0035)*(diff<16)*(cv2.absdiff(alpha,oldalpha)<100)
                    correction=weight*(oldalpha.astype(np.float32)-alpha)
                    scores=cv2.add(scores,cv2.resize(correction,(w,h)),dtype=cv2.CV_8U)
            if cv2.countNonZero(prior):self.box=cv2.boundingRect(prior)
        with torch.inference_mode():
            vec=_descriptor(self.features,alpha)
            match=1.
            if self.anchor is not None and vec is not None:
                match=float((torch.stack([self.anchor,*self.prototypes])@vec).max())
            elif vec is not None:
                self.anchor=vec
        empty=not cv2.countNonZero(mask)
        if self.cut:self.blocked=True
        if self.blocked and not self.cut and match>.72 and not empty:self.blocked=False
        weak=empty or self.blocked or (self.guard and frame and
            ((match<.19+self.guard*.0018 and overlap<.44) or
             (overlap<.10 and match<.48) or (ratio<.065 and match<.60)))
        confidence=(.57*np.clip(match,0,1)+.26*overlap+.17*min(1,ratio,1/max(.01,ratio)))
        self.confidence=0 if weak else int(round(100*confidence))
        good=not weak and (not frame or self.confidence>=self.threshold)
        if repair is not None and not weak and not self.cut:
            corrected = repair(scores)
            if corrected is not scores:
                # The video encoder saw the incomplete prediction. Do not
                # teach it to ignore the recovered part on subsequent frames.
                good = False
                scores = corrected
                alpha = cv2.resize(scores, shape, interpolation=cv2.INTER_AREA)
        self._commit(good,match)
        if good and vec is not None and frame and match>.58 and abs(frame)%4==0:
            self.prototypes.append(vec)
        if weak:
            self.lost+=1
            if self.recover and frame:scores=np.zeros_like(scores)
        else:
            self.lost=0
            if good or overlap>.40:self.previous=(frame,gray,alpha)
        self.features=None
        return scores


def preserve_edges(alpha,scores,threshold,strength):
    """Don't let closing/fill erase high-certainty gaps and thin projections."""
    margin=max(12,round(58-.4*strength))
    fg=cv2.compare(scores,min(255,threshold+margin),cv2.CMP_GE)
    bg=cv2.compare(scores,max(0,threshold-margin),cv2.CMP_LE)
    alpha=cv2.bitwise_and(cv2.bitwise_or(alpha,fg),cv2.bitwise_not(bg))
    # Continuous subpixel matte near a true probability crossing only.
    band=cv2.morphologyEx(alpha,cv2.MORPH_GRADIENT,None)
    lut=np.clip((np.arange(256)-threshold)*1.32+127.5,0,255).round().astype(np.uint8)
    soft=cv2.LUT(scores,lut)
    band[cv2.compare(alpha,128,cv2.CMP_GE)!=_small_mask(soft)]=0
    cv2.copyTo(soft,band,alpha)
    return alpha


def region(scores,level):
    """Prioritize a small subject, then concave and uncertain silhouette sections."""
    h,w=scores.shape
    k=min(1.,512/max(h,w))
    sm=cv2.resize(scores,(max(2,round(w*k)),max(2,round(h*k))))
    mask=_small_mask(sm)
    x,y,a,b=cv2.boundingRect(mask)
    if min(a,b)<3:return None
    if max(a/sm.shape[1],b/sm.shape[0])<.70:
        side=max(64,int(max(a,b)*1.42/k))
        cx,cy=(x+a/2)/k,(y+b/2)/k
    else:
        if level<2:return None
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
        gaps=cv2.subtract(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel),mask)
        edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,None)
        uncertainty=cv2.min(sm,255-sm)
        saliency=gaps.astype(np.float32)+.24*edge+uncertainty
        r=max(12,min(sm.shape)//7)
        energy=cv2.boxFilter(saliency,-1,(2*r+1,2*r+1),borderType=cv2.BORDER_CONSTANT)
        _,peak,_,(cx,cy)=cv2.minMaxLoc(energy)
        if peak<12:return None
        side=round(r*3.5/k)
        cx,cy=cx/k,cy/k
    l,t=max(0,min(w-side,round(cx-side/2))),max(0,min(h-side,round(cy-side/2)))
    return l,t,min(w,l+side),min(h,t+side)


def refine_region(memory,frame,rgb,scores,query,points):
    """Run an independent SAM pass, never injecting crop features into video memory."""
    if not memory.level or memory.lost or min(scores.shape)<80:return scores
    every=(12,6,3,1)[memory.level]
    if frame and memory.adaptive and memory.confidence>=memory.threshold and abs(frame-memory.last_detail)<every:
        return scores
    bounds=region(scores,memory.level)
    if bounds is None:return scores
    x,y,r,b=bounds
    memory.last_detail=frame
    patch=scores[y:b,x:r]
    mask=_small_mask(patch)
    h,w=mask.shape
    if cv2.countNonZero(mask)<24:return scores
    clicks=[[px-x,py-y,c] for px,py,c in points if x<=px<r and y<=py<b]
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)
    for _ in range(3):
        _,d,_,(cx,cy)=cv2.minMaxLoc(dist)
        if d<2:break
        clicks.append([cx,cy,1])
        cv2.circle(dist,(cx,cy),max(round(min(h,w)*.19),int(d)),0,-1)
    if not any(p[2] for p in clicks):return scores
    # A tight box keeps the second pass on the intended part at higher resolution.
    l,t,a,c=cv2.boundingRect(mask)
    box=[max(0,l-3),max(0,t-3),min(w-1,l+a+3),min(h-1,t+c+3)]
    part=query(rgb[y:b,x:r],dict(points=clicks,box=box))
    result=_small_mask(part)
    if _iou(mask,result)<.65 or any(bool(result[int(py),int(px)])!=bool(label) for px,py,label in clicks):
        return scores
    # Limit disagreements to the object contour or narrow negative space.
    rad=max(3,min(h,w)//28)
    band=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,None,iterations=rad)
    yy,xx=np.ogrid[:h,:w]
    ramp=np.minimum(np.minimum(yy,h-1-yy),np.minimum(xx,w-1-xx))
    weight=np.minimum(1,ramp.astype(np.float32)/max(3,rad))*(band>0)*.79
    enhanced=scores.copy()
    enhanced[y:b,x:r]=(patch+(part.astype(np.float32)-patch)*weight).round().astype(np.uint8)
    return enhanced

def local_add(prior,proposal,point):
    """Apply only the new region touched by the Add click, including its soft rim."""
    x,y=map(int,point[:2])
    h,w=prior.shape
    radius=max(3,min(24,round(.014*min(h,w))))
    delta=cv2.bitwise_and(_small_mask(proposal),cv2.bitwise_not(_small_mask(prior)))
    # A click near an existing edge can land a few pixels inside the old mask.
    if not delta[y,x]:
        l,t=max(0,x-radius),max(0,y-radius)
        v,u=np.nonzero(delta[t:y+radius+1,l:x+radius+1])
        if not len(u):return prior.copy()
        d=(u+l-x)**2+(v+t-y)**2
        j=d.argmin()
        if d[j]>radius**2:return prior.copy()
        x,y=int(u[j]+l),int(v[j]+t)
    # Do not follow a one-pixel halo around the entire prior silhouette to
    # a remote object. Retain the directly clicked patch even on thin details.
    core=cv2.erode(delta,None,iterations=1)
    if core[y,x]:
        cv2.floodFill(core,None,(x,y),127,flags=4)
        keep=cv2.dilate(cv2.compare(core,127,cv2.CMP_EQ),None,iterations=2)
    else:
        cv2.floodFill(delta,None,(x,y),127,flags=4)
        keep=cv2.dilate(cv2.compare(delta,127,cv2.CMP_EQ),None)
    return cv2.max(prior,cv2.bitwise_and(proposal,keep))


def stationary_spill(mask,prior,gray,old,previous):
    """Find newly included, stationary background with a real separating edge."""
    if _iou(mask,prior)<.6:return None
    # Protect both the previous screen position and its motion prediction.
    keep=cv2.dilate(cv2.bitwise_or(prior,previous),None,iterations=1)
    growth=cv2.subtract(mask,keep)
    minimum=max(40,round(.01*cv2.countNonZero(prior)))
    if cv2.countNonZero(growth)<minimum:return None
    n,ids,stats,_=cv2.connectedComponentsWithStats(growth,connectivity=4)
    choices=np.flatnonzero(stats[:,4]>=minimum)
    if len(choices)<2:return None
    # Demand persistent background texture and a visible seam. A newly
    # revealed limb or a flat region with ambiguous motion stays selected.
    diff=cv2.absdiff(gray,old)
    edges=cv2.Canny(gray,26,68)
    persistent=cv2.bitwise_and(edges,cv2.dilate(cv2.Canny(old,26,68),None))
    seam=cv2.dilate(edges,None,iterations=2)
    contact=cv2.dilate(keep,None)
    discard=np.zeros(n,np.uint8)
    for j in choices[choices!=0]:
        x,y,w,h,area=stats[j]
        if min(w,h)<9 or area<minimum:continue
        roi=np.s_[y:y+h,x:x+w]
        part=ids[roi]==j
        if np.mean(diff[roi][part]<9)<.91:continue
        if np.count_nonzero(persistent[roi][part])<max(5,.04*area):continue
        base=part & (contact[roi]!=0)
        if base.any() and np.mean(seam[roi][base]!=0)>.75:discard[j]=1
    return discard[ids] if discard.any() else None


def reject_spill(mask,prior):
    """Reject new bulky islands linked through a narrow contact in motion space."""
    radius=max(2,round(min(mask.shape)*.011))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    core=cv2.erode(mask,kernel)
    n,lab,stats,_=cv2.connectedComponentsWithStats(core)
    if n<3:return None
    near=cv2.dilate(prior,kernel,iterations=2)
    hits=np.bincount(lab[near!=0],minlength=n)
    area=stats[:,cv2.CC_STAT_AREA]
    seen=hits>.25*area
    seen[0]=False
    if not seen.any():return None
    reject=(hits==0)&(area>=max(10,cv2.countNonZero(prior)*.004))
    reject[0]=False
    if not reject.any():return None
    # Conservative guard for a jump to a new location or a large scale change.
    if cv2.countNonZero(cv2.bitwise_and(prior,mask))<.68*cv2.countNonZero(prior):return None
    # Reconstruct the connected spill up to the protected motion envelope,
    # including narrow tails. Never erase overlapping or previously known pixels.
    free=cv2.bitwise_and(mask,cv2.bitwise_not(near))
    _,islands=cv2.connectedComponents(free,connectivity=8)
    drop=np.zeros(int(islands.max())+1,np.uint8)
    drop[islands[reject[lab]]]=1
    drop[islands[seen[lab]]]=0
    drop[0]=0
    return drop[islands]


def inference_stride(size,accuracy,adaptive):
    """Maximum gap between full predictions. Motion checks may shorten it."""
    if not adaptive:return 1
    base=6 if size==384 else 3 if size==512 else 1
    return max(1,base+5-accuracy)


def verification_due(frame,accuracy):
    if accuracy<=5:return False
    return abs(frame)%(8,5,3,2,1)[accuracy-6]==0


def verify_crop(rgb,scores,query,points):
    """Independent flipped ROI pass. Never write the second view into video memory."""
    h,w=scores.shape
    mask=_small_mask(scores)
    x,y,a,b=cv2.boundingRect(mask)
    if min(a,b)<4 or min(h,w)<32:return scores
    pad=max(16,round(.2*max(a,b)))
    l,t,r,d=max(0,x-pad),max(0,y-pad),min(w,x+a+pad),min(h,y+b+pad)
    roi=np.s_[t:d,l:r]
    old=mask[roi]
    cx,cy=cv2.minMaxLoc(cv2.distanceTransform(old,cv2.DIST_L2,3))[3]
    clicks=[[r-1-int(px),int(py)-t,int(add)] for px,py,add in points if l<=px<r and t<=py<d]
    if not any(p[2] for p in clicks):clicks.append([r-l-1-cx,cy,1])
    box=[max(0,r-x-a-3),max(0,y-t-3),min(r-l-1,r-x+2),min(d-t-1,y-t+b+2)]
    second=query(cv2.flip(rgb[roi],1),dict(points=clicks,box=box))
    if any((second[py,px]>=128)!=bool(label) for px,py,label in clicks):return scores
    part=cv2.flip(second,1)
    if _iou(old,_small_mask(part))<.78:return scores
    # Blend only the uncertain boundary. Keep confident interiors and holes.
    band=cv2.morphologyEx(old,cv2.MORPH_GRADIENT,None,iterations=max(2,min(12,round(max(w,h)/240))))
    out=scores.copy()
    cv2.copyTo(cv2.addWeighted(scores[roi],.60,part,.40,0),band,out[roi])
    return out
