"""Negative space recovery at the OFX mask resolution."""
import cv2
import numpy as np


def enclosed(scores, threshold=128):
    """Background separated from every border by foreground, including
    openings in a subject cropped by the frame. No size-based auto-fill.
    """
    outside = cv2.compare(scores, threshold, cv2.CMP_LT)
    padded = cv2.copyMakeBorder(outside,1,1,1,1,cv2.BORDER_CONSTANT,value=255)
    cv2.floodFill(padded,None,(0,0),0,flags=4)
    return padded[1:-1,1:-1]


def protect_openings(scores, result, threshold=128):
    """Restore just the enclosed negative space that a cleanup pass covered."""
    changed = cv2.bitwise_and(cv2.compare(scores,threshold,cv2.CMP_LT),
                              cv2.compare(result,threshold,cv2.CMP_GE))
    if not cv2.countNonZero(changed):
        return result
    keep = cv2.bitwise_and(changed,enclosed(scores,threshold))
    if not cv2.countNonZero(keep):
        return result
    out = result.copy()
    cv2.copyTo(scores,keep,out)
    return out


def track_opening(old, before, image, alpha, rgb, scores, query):
    """Check for a lost enclosed opening. The original hole is only a cue
    for a new SAM query, never a cookie cutter applied to a moving arm.
    """
    gaps = enclosed(before)
    if cv2.countNonZero(gaps) < 24:
        return scores
    n, ids, stats, _ = cv2.connectedComponentsWithStats(gaps,connectivity=4)
    lost = np.bincount(ids[alpha>=128], minlength=n)
    area = stats[:,4]
    valid = np.flatnonzero((area>=24) & (lost>.55*area) & (area<.16*alpha.size))
    valid = valid[valid!=0]
    if not len(valid):
        return scores
    h,w = alpha.shape
    sy,sx = np.array(scores.shape)/np.array(alpha.shape)
    for k in valid[np.argsort(-area[valid])[:3]]:
        x,y,a,b = map(int,stats[k,:4])
        if min(a,b)<4:
            continue
        # Check that the same local structure is visible now. A solid
        # sleeve covering the opening must be free to close it.
        margin = max(4,min(12,round(max(a,b)*.25)))
        l,t,r,d = max(0,x-margin),max(0,y-margin),min(w,x+a+margin),min(h,y+b+margin)
        search = max(8, min(28, max(a,b)//2))
        u,v = max(0,l-search),max(0,t-search)
        window = image[v:d+search,u:r+search]
        template = old[t:d,l:r]
        if max(cv2.meanStdDev(template)[1].ravel())<7:
            continue
        _,match,_,(mx,my) = cv2.minMaxLoc(cv2.matchTemplate(window,template,cv2.TM_CCOEFF_NORMED))
        if match < .68:
            continue
        dx,dy = mx+u-l,my+v-t
        shifted = image[t+dy:d+dy,l+dx:r+dx]
        hole = (ids[t:d,l:r]==k).astype(np.uint8)
        if max(cv2.mean(cv2.absdiff(template,shifted),mask=hole)[:3])>29:
            continue
        if cv2.mean(alpha[t+dy:d+dy,l+dx:r+dx],mask=hole)[0]<154:
            continue
        # Ask for the background patch with foreground exclusion points.
        pad = max(14,max(a,b))
        x,y = x+dx,y+dy
        left,top = max(0,round((x-pad)*sx)),max(0,round((y-pad)*sy))
        roi = np.s_[top:round((y+b+pad)*sy),left:round((x+a+pad)*sx)]
        patch = rgb[roi]
        transform = np.array([[sx,0,(l+dx+.5)*sx-.5-left],[0,sy,(t+dy+.5)*sy-.5-top]])
        target = cv2.warpAffine(hole,transform,patch.shape[:2][::-1],flags=cv2.INTER_NEAREST)
        _,radius,_,(cx,cy) = cv2.minMaxLoc(cv2.distanceTransform(target,cv2.DIST_L2,3))
        if radius<2 or scores[roi][cy,cx]<128:
            continue
        prompts = [[cx,cy,1]]
        ring = cv2.dilate(target,None,iterations=max(3,round(3*max(sx,sy))))
        for vx,vy in ((1,0),(-1,0),(0,1),(0,-1)):
            for step in range(int(radius),max(patch.shape[:2])):
                px,py = cx+vx*step,cy+vy*step
                if not (0<=px<patch.shape[1] and 0<=py<patch.shape[0]):
                    break
                if not ring[py,px] and scores[roi][py,px]>=180:
                    prompts.append([px,py,0])
                    break
        if len(prompts)<3:
            continue
        result = query(patch,dict(points=prompts))
        _,labels = cv2.connectedComponents(cv2.compare(result,128,cv2.CMP_GE))
        key = labels[cy,cx]
        if not key:
            return scores
        selected = labels==key
        common = np.count_nonzero(selected & (target!=0))
        if common<.55*cv2.countNonZero(target) or common<.73*selected.sum():
            return scores
        cut = selected & (ring!=0)
        out = scores.copy()
        out[roi][cut] = np.minimum(scores[roi][cut],255-result[cut])
        return out
    return scores


def _spans(rgb,mask,reach,contrast):
    """Pair opposing edge peaks along a scanline, including slanted gaps."""
    h,w=mask.shape
    spans=np.zeros_like(mask)
    if w<9:return spans
    delta=cv2.absdiff(rgb[:,1:],rgb[:,:-1])
    grad=cv2.max(cv2.max(delta[:,:,0],delta[:,:,1]),delta[:,:,2])
    peaks=cv2.compare(grad,contrast,cv2.CMP_GE)
    peaks[grad<cv2.dilate(grad,np.ones((1,3),np.uint8))]=0
    # Collapse flat maxima and pair successive walls only.
    peaks[:,1:][peaks[:,:-1]!=0]=0
    y,x=np.nonzero(peaks)
    if len(x)<2 or len(x)>.12*h*w:return spans
    a,b=x[:-1],x[1:]
    valid=(y[1:]==y[:-1])&(a>=2)&(b<w-3)&(b-a>=2)&(b-a<=reach)
    y,a,b=y[:-1][valid],a[valid],b[valid]
    if not len(a):return spans
    # A gap must have selected material on both sides. Sample one pixel
    # inside each bank so antialiasing at the edge doesn't dominate.
    valid=(mask[y,a-1]!=0)&(mask[y,b+2]!=0)
    y,a,b=y[valid],a[valid],b[valid]
    if not len(a):return spans
    left=rgb[y,a-1].astype(np.float32)
    right=rgb[y,b+2].astype(np.float32)
    mid=rgb[y,(a+b+1)//2].astype(np.float32)
    l,r=left-mid,right-mid
    # The two transitions must face each other. No global colour lookup.
    dot=(l*r).sum(1)
    norm=np.sqrt((l*l).sum(1)*(r*r).sum(1))
    ok=(dot>.76*norm)&(norm>contrast**2*3)
    y,a,b=y[ok],a[ok],b[ok]
    polarity=np.where(l[ok].sum(axis=1)>0,1,2).astype(np.uint8)
    spans[y,a+1]=polarity
    spans[y,b+1]-=polarity
    return np.cumsum(spans,axis=1,dtype=np.uint8)


def recover_gaps(alpha,rgb,scores,threshold,cell,strength,points,holes=0):
    """Only subtract from the current mask. Protect intentional fills and dots."""
    if not strength or rgb is None:return alpha
    mask=cv2.compare(alpha,128,cv2.CMP_GE)
    x,y,w,h=cv2.boundingRect(mask)
    if min(w,h)<8:return alpha
    pad=max(8,cell*2)
    l,t=max(0,x-pad),max(0,y-pad)
    roi=np.s_[t:y+h+pad,l:x+w+pad]
    cut=np.zeros_like(mask[roi])
    base=mask[roi]
    # Undo cleanup across a connected, confident SAM opening. Keep one-cell
    # noise, user-specified hole filling and softness near the true boundary.
    bg=cv2.compare(scores[roi],max(0,threshold-8),cv2.CMP_LT)
    missing=cv2.bitwise_and(bg,base)
    if cv2.countNonZero(missing):
        n,ids,stats,_=cv2.connectedComponentsWithStats(missing,connectivity=4)
        reliable=(stats[:,4]>=max(5,cell*2,holes+1))&(np.maximum(stats[:,2],stats[:,3])>=cell*2)
        low=cv2.compare(scores[roi],max(0,threshold-35),cv2.CMP_LT)
        reliable&=np.bincount(ids[low!=0],minlength=n)>=3
        reliable[0]=False
        cut[reliable[ids]]=255
        del ids,stats,low,missing
    # Keep label allocations bounded for large sources. Only the scan
    # stage uses a reduced grid. Clean-up recovery stays at source scale.
    original_shape=base.shape
    image=rgb[roi]
    scale=min(1.,1280/max(original_shape))
    if scale<1:
        shape=tuple(max(1,round(v*scale)) for v in original_shape[::-1])
        base=cv2.resize(base,shape,interpolation=cv2.INTER_NEAREST)
        bg=cv2.resize(bg,shape,interpolation=cv2.INTER_NEAREST)
        image=cv2.resize(image,shape,interpolation=cv2.INTER_AREA)
    slots=np.zeros_like(base)
    # Use short strips to limit temporary gradient buffers.
    reach=min(192,max(16,round(max(base.shape)*(.15+strength*.002))))
    contrast=max(13,round(32-strength*.17))
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)

    exterior=base==0
    selected=cv2.countNonZero(base)
    def scan(img,m):
        spans=np.empty_like(m)
        for start in range(0,len(m),192):
            spans[start:start+192]=_spans(img[start:start+192],m[start:start+192],reach,contrast)
        return spans
    has_negative=any(not add for _,_,add in points)
    for transpose in (False,True):
        spans=scan(image.transpose(1,0,2),base.T).T if transpose else scan(image,base)
        if not cv2.countNonZero(spans):continue
        axis=np.ones((5,1) if transpose else (1,5),np.uint8)
        gradient=cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,axis)
        opened=cv2.erode(exterior.astype(np.uint8),np.ones((1,3) if transpose else (3,1),np.uint8))
        for polarity in (1,2):
            surface=cv2.compare(spans,polarity,cv2.CMP_EQ)
            if not cv2.countNonZero(surface):continue
            if not has_negative and not cv2.countNonZero(cv2.bitwise_and(surface,opened)):continue
            # Carry an established pair across short horizontal texture seams.
            kernel=np.ones((1,5) if transpose else (5,1),np.uint8)
            linked=cv2.morphologyEx(surface,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
            n,ids,stats,_=cv2.connectedComponentsWithStats(linked,connectivity=8)
            # An open finger/leg channel starts in known negative space, then
            # runs between aligned contours into a falsely bridged region.
            # Require a run of fully open scanlines, not a single clipped edge
            # touching an unrelated fold or a row of fingertips.
            hits=np.bincount(ids[(opened!=0)&(surface!=0)],minlength=n)
            length=stats[:,2 if transpose else 3]
            width=stats[:,3 if transpose else 2]
            keep=(length>=7)&(length>=.95*width)&(hits>=9)&(hits>=.045*stats[:,4])
            area=stats[:,4]
            keep&=(area>=max(16,holes*scale*scale+1))&(area<.25*selected)
            keep&=(area>=.27*width*length)
            if not has_negative and not keep[1:].any():continue
            narrow=(width<=max(12,cell*3))&(hits>.48*area)
            # The filled background can be striped along the gap. Check
            # smoothness across the two banks independently on each row.
            interior=cv2.erode(surface,axis)
            count=np.bincount(ids[interior!=0],minlength=n)
            stable=np.bincount(ids[(interior!=0)&(gradient<12)],minlength=n)
            keep&=narrow|((count>.24*area)&(stable>.78*count)&((hits>.08*area)|((length>=45)&(stable>.86*count))))
            # A Remove dot can seed a completely enclosed opening. A
            # positive point on that same component vetoes automatic cuts.
            protected=[]
            for u,v,add in points:
                px,py=int((u-l)*scale),int((v-t)*scale)
                if not (0<=px<base.shape[1] and 0<=py<base.shape[0]):continue
                j=ids[py,px]
                if add:protected.append(j)
                elif 8<=area[j]<.20*selected and length[j]>=5:keep[j]=True
            keep[protected]=False
            keep[0]=False
            if not keep.any():continue
            # Reconnect a broken scan only where opposing scanlines agree.
            # Never reconnect a tiny finger slot across a whole knuckle.
            wide=keep&(width>=18)&(length>32)
            slots[keep[ids]&((surface!=0)|wide[ids])]=255
            # Once a wide opening is confirmed, follow its end around a
            # change of material (e.g. skin to a shirt). Stop at a real edge.
            for j in np.flatnonzero(wide)[:4]:
                x0,y0,cw,ch,size=stats[j]
                pad=min(56,max(6,round(length[j]*.25)))
                box=np.s_[max(0,y0-pad):y0+ch+pad,max(0,x0-pad):x0+cw+pad]
                walls=cv2.Canny(image[box],24,60)
                walls=cv2.morphologyEx(walls,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
                num,parts,areas,_=cv2.connectedComponentsWithStats(cv2.bitwise_not(walls),connectivity=4)
                overlap=np.bincount(parts[ids[box]==j],minlength=num)
                extend=(overlap>.55*areas[:,4])&(overlap>=max(12,.04*size))
                extend[0]=False
                for edge in (parts[0],parts[-1],parts[:,0],parts[:,-1]):extend[edge]=False
                for u,v,add in points:
                    px=int((u-l)*scale)-box[1].start
                    py=int((v-t)*scale)-box[0].start
                    if add and 0<=px<parts.shape[1] and 0<=py<parts.shape[0]:
                        extend[parts[py,px]]=False
                slots[box][extend[parts]]=255
    if scale<1:slots=cv2.resize(slots,original_shape[::-1],interpolation=cv2.INTER_NEAREST)
    cut=cv2.bitwise_or(cut,slots)
    for u,v,add in points:
        if add:cv2.circle(cut,(int(u)-l,int(v)-t),max(2,cell),0,-1)
    if not cv2.countNonZero(cut):return alpha
    out=alpha.copy()
    out[roi][cut!=0]=0
    return out
