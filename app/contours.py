"""Learned contour support for the SAM mask. Inputs are source RGB and alpha."""
import cv2
import numpy as np

# Fitted by python -m tests.train_contours on procedural silhouettes.
WEIGHTS=(-1.32994,8.75608,.39177,3.34338,-.947,-1.52647,-5.77062,-1.9707,
         .93722,2.22981,-.57113,1.62635,.32182,-5.0651,5.07003,-.99978,.16562,3.72706,.85389)


def regions(rgb,mask,cell):
    # Split the proposed silhouette into connected areas along real image
    # edges. Keep edge detection independent of foreground/background hues.
    edges=cv2.Canny(cv2.GaussianBlur(rgb,(3,3),.65),24,60,L2gradient=True)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    inner=cv2.subtract(mask,edges)
    n,labels,stats,_=cv2.connectedComponentsWithStats(inner,connectivity=4)
    area=stats[:,4].astype(np.float32)
    # Measure how much of each contour is supported by a source edge,
    # how much crosses free space and how much separates two masked parts.
    rim=cv2.subtract(inner,cv2.erode(inner,None))
    near=cv2.dilate(edges,None)
    exterior=cv2.bitwise_not(mask)
    mouth=cv2.bitwise_and(rim,cv2.dilate(cv2.subtract(exterior,edges),None))
    exposed=cv2.bitwise_and(mouth,cv2.bitwise_not(near))
    inside=cv2.bitwise_and(rim,cv2.erode(mask,None,iterations=2))
    def count(a):
        return np.bincount(labels[a!=0],minlength=n).astype(np.float32)
    perim=np.maximum(1,count(rim))
    opening=count(mouth)
    free=count(exposed)
    separator=count(inside)
    # Opposite gradient walls are evidence of a gap even in a multicolour
    # background. Do not use global pixel similarity for membership.
    span=min(64,max(8,cell*6))
    def pair(a):
        k=np.ones((1,span+1),np.uint8)
        return cv2.bitwise_and(cv2.dilate(a,k,anchor=(0,0)),cv2.dilate(a,k,anchor=(span,0)))
    between=cv2.bitwise_or(pair(edges),pair(edges.T).T)
    paired=count(cv2.bitwise_and(between,inner))/np.maximum(1,area)
    # A leakage path extends across the proposed boundary without a real
    # outline. Count how far the same edge-delimited surface continues.
    nopen,surfaces,stats_open,_=cv2.connectedComponentsWithStats(cv2.bitwise_not(edges),connectivity=4)
    on=np.bincount(surfaces[inner!=0],minlength=nopen)
    fractions=1-on/np.maximum(1,stats_open[:,4])
    parent=np.zeros(n,np.int32)
    parent[labels[rim!=0]]=surfaces[rim!=0]
    background=fractions[parent]
    unsupported=count(cv2.bitwise_and(mouth,cv2.bitwise_not(cv2.dilate(near,None,iterations=2))))
    aligned=count(cv2.bitwise_and(rim,cv2.bitwise_and(near,cv2.dilate(exterior,None,iterations=2))))
    # Local contrast is supporting evidence. Require both containment by
    # the image edges and continuity through the opening.
    smooth=cv2.GaussianBlur(rgb,(5,5),1.1)
    delta=cv2.absdiff(smooth,cv2.blur(smooth,(11,11)))
    detail=cv2.transform(delta,np.array([[.33,.34,.33]],np.float32))
    def mean(plane,values):
        indices=labels[plane!=0]
        return np.bincount(indices,weights=values[plane!=0],minlength=n)/np.maximum(1,np.bincount(indices,minlength=n))
    texture=mean(inner,cv2.blur(edges,(11,11)))/255
    outer=mean(mouth,detail)
    ridge=mean(inside,detail)
    features=np.column_stack((np.ones(n),opening/perim,free/perim,separator/perim,
                              paired,np.minimum(1,free/6),np.minimum(1,area/(perim*cell*2)),
                              np.minimum(1,separator/12),background,background*paired,
                              background*np.minimum(1,separator/12),unsupported/perim,
                              np.minimum(1,unsupported/5),aligned/perim,
                              np.minimum(1,free/np.maximum(1,opening)),
                              np.minimum(1,outer/18),np.minimum(1,ridge/18),texture,
                              np.minimum(1,np.maximum(0,ridge-outer)/12)))
    eligible=(area>=5)&(opening>=2)&(area<.22*cv2.countNonZero(mask))&(separator>=3)
    eligible[0]=False
    return labels,features,eligible


def trim_rim(mask,img,points,cell,strength):
    """Trace the nearest source transition across a narrow excess rim."""
    if min(mask.shape)<10 or strength<30:return mask
    rim=cv2.subtract(mask,cv2.erode(mask,None))
    # Inspect boundary samples only. Work in the bounded contour ROI.
    y,x=np.nonzero(rim)
    if not len(x) or len(x)>90000:return mask
    depth=min(5,max(2,round(cell*strength/90)))
    margin=depth+3
    valid=(x>=margin)&(y>=margin)&(x<mask.shape[1]-margin)&(y<mask.shape[0]-margin)
    x,y=x[valid],y[valid]
    cut=np.zeros_like(mask)
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        ok=(mask[y-dy,x-dx]==0)&(mask[y-2*dy,x-2*dx]==0)&(mask[y+dy,x+dx]>0)
        if not ok.any():continue
        v,u=y[ok],x[ok]
        def sample(d):return img[v+d*dy,u+d*dx].astype(np.int16)
        def dist(a,b):return np.max(np.abs(a-b),axis=1)
        outside=sample(-2)
        flat=dist(outside,sample(-1))<9
        a=sample(0)
        b=sample(1)
        for k in range(depth):
            c=sample(k+2)
            d=sample(k+3)
            contrast=dist(outside,c)
            flat&=(dist(outside,a)<14)&(mask[v+k*dy,u+k*dx]>0)
            good=flat&(dist(outside,a)<contrast*.34)&(contrast>34)&(dist(c,d)<11)&(dist(a,b)>dist(b,c))&(dist(a,b)>contrast*.38)
            good&=(mask[v+(k+2)*dy,u+(k+2)*dx]>0)
            if good.any():
                for j in range(k+1):cut[v[good]+j*dy,u[good]+j*dx]=255
            flat&=~good
            a,b=b,c
    # Isolated pixels in noisy footage do not define a contour.
    cut[cv2.boxFilter(cut,cv2.CV_16U,(3,3),normalize=False)<3*255]=0
    for u,v,add in points:
        if add:cv2.circle(cut,(int(u),int(v)),cell,0,-1)
    return cv2.subtract(mask,cut)


def trace_outline(alpha,rgb,cell,strength,points):
    if not strength or rgb is None:return alpha
    binary=cv2.compare(alpha,128,cv2.CMP_GE)
    x,y,w,h=cv2.boundingRect(binary)
    if min(w,h)<8 or cv2.countNonZero(binary)==binary.size:return alpha
    # Bound working memory on UHD and larger source frames.
    pad=max(32,cell*6)
    l,t=max(0,x-pad),max(0,y-pad)
    roi=np.s_[t:y+h+pad,l:x+w+pad]
    mask=binary[roi]
    scale=min(1.,960/max(mask.shape))
    img=rgb[roi]
    if scale<1:
        shape=tuple(max(1,round(a*scale)) for a in mask.shape[::-1])
        mask=cv2.resize(mask,shape,interpolation=cv2.INTER_NEAREST)
        img=cv2.resize(img,shape,interpolation=cv2.INTER_AREA)
    cell=max(2,round(cell*scale))
    local=[(round((u-l)*scale),round((v-t)*scale),add) for u,v,add in points]
    trimmed=trim_rim(mask,img,local,cell,strength)
    def finish(out):
        cut=cv2.subtract(mask,out)
        if not cv2.countNonZero(cut):return alpha
        if scale<1:cut=cv2.resize(cut,binary[roi].shape[::-1],interpolation=cv2.INTER_NEAREST)
        result=alpha.copy()
        result[roi][cut!=0]=0
        return result
    labels,features,eligible=regions(img,trimmed,cell)
    score=features@np.asarray(WEIGHTS)
    # A dense texture of small edges makes the path unreliable.
    if eligible.sum()>18 and np.mean(features[eligible,17])>.24:return finish(trimmed)
    reject=eligible & (score>4.5-.03*strength)
    # Require an open route to actual background at normal strength.
    reject&=(features[:,8]>.75)&(features[:,5]>=.33)&(features[:,18]>.30)&(features[:,17]<.18)
    # A long open channel can have a tiny mouth but two continuous walls.
    slot=(features[:,3]>.60)&(features[:,4]>.90)&(features[:,8]>.85)&(features[:,13]<.25)
    reject|=eligible & slot & (score>2.5-.023*strength)&(features[:,7]>=.99)&(features[:,16]>.66)
    # A walking gap may occupy most of the visible channel. Require
    # high contrast across the walls and low contrast at its mouth.
    fork=(features[:,3]>.55)&(features[:,4]>.8)&(features[:,8]>.35)&(features[:,13]<.2)
    fork&=(features[:,18]>.35)&(features[:,16]>.60)&(features[:,5]>.9)
    reject|=eligible & fork & (score>1.65-.029*strength)
    if not reject.any():return finish(trimmed)
    # Textured fabric can contain apparent "slots". Confirm that the
    # proposed patch has a coherent interior before cutting through it.
    core=cv2.erode((labels>0).astype(np.uint8),None)!=0
    idx=labels[core]
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)[core].astype(np.float32)
    count=np.bincount(idx,minlength=len(reject))
    def avg(a):return np.bincount(idx,weights=a,minlength=len(reject))/np.maximum(1,count)
    reject&=(count>=5)&(avg(gray**2)-avg(gray)**2 < (2.5+strength*.045)**2)
    if not reject.any():return finish(trimmed)
    protect=np.zeros_like(mask)
    for u,v,add in local:
        if add:cv2.circle(protect,(u,v),cell,255,-1)
    reject[labels[protect!=0]]=False
    return finish(np.where(reject[labels],np.uint8(0),trimmed))
