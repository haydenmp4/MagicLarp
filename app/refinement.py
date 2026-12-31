import cv2
import numpy as np
from app.project import get
from app.tracking import paint

# min, max, default. Spatial parameters use source pixels.
CONTROLS = {
    "Threshold": (1, 254, 128), "Grow / shrink": (-32, 32, 0),
    "Feather": (0, 32, 0), "Smooth": (0, 10, 0),
    "Remove specks": (0, 2000, 0), "Fill holes": (0, 5000, 0),
    "Edge guide": (0, 12, 0), "Temporal %": (0, 35, 0), "Opacity %": (0, 100, 100)
}
VIEWS = ["Overlay", "Original", "Matte", "Foreground", "Background", "Transparency", "Compare"]


def tolerance_threshold(value):
    """Map selection tolerance to SAM confidence. Keep the original midpoint."""
    if not 0 <= value <= 100:
        raise ValueError("Tolerance outside 0 to 100")
    return 128 + round((50 - value) * 2.4)


def remove_small(binary, area):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    keep = stats[:, cv2.CC_STAT_AREA] > area
    keep[0] = False
    return keep[labels].astype(np.uint8)*255


def guided_edges(mask, rgb, radius):
    """Local linear guided filter. Use source luminance to preserve real edges."""
    window = (2*radius+1,)*2
    def mean(x):
        return cv2.boxFilter(x,cv2.CV_32F,window)
    guide = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    alpha = mask.astype(np.float32)
    g, a = mean(guide), mean(alpha)
    slope = (mean(guide*alpha)-g*a)/(mean(guide*guide)-g*g+.001)
    intercept = a-slope*g
    return np.clip(mean(slope)*guide+mean(intercept),0,255).round().astype(np.uint8)


def heal_bands(mask, radius, strong):
    """Bridge repeated thin dropouts without closing a single wide opening."""
    window = 8*radius+1
    changes = cv2.absdiff(mask[:,1:],mask[:,:-1])
    changes = cv2.copyMakeBorder(changes,0,0,0,1,cv2.BORDER_CONSTANT)
    # Count transitions in a strip of three scanlines. Two or more nearby
    # dropouts give at least four transitions. A normal silhouette gives one.
    count = cv2.boxFilter(changes,cv2.CV_16U,(window,3),normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    repeated = count >= 4*3*255
    if not repeated.any():
        return mask
    support = cv2.blur(mask,(window,5))
    filled = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,2*radius+1),np.uint8),
                              borderType=cv2.BORDER_REPLICATE)
    repeated &= support >= (105 if strong else 122)
    return np.where(repeated,filled,mask)


def fill_interiors(mask, points, strong):
    """Fill enclosed gaps, preserving the exterior and user-marked openings."""
    h,w = mask.shape
    count,labels,stats,_ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask),8)
    if count<=1:
        return
    fill = stats[:,cv2.CC_STAT_AREA] <= h*w*(.035 if strong else .009)
    fill[0] = False
    for border in (labels[0],labels[-1],labels[:,0],labels[:,-1]):
        fill[border] = False
    for x,y,add in points:
        if not add:
            fill[labels[min(h-1,max(0,int(y))),min(w-1,max(0,int(x)))]] = False
    mask[fill[labels]] = 255


def clean_selection(scores, threshold, size, strength, points=(), preserve_openings=False):
    """Smooth decoder-grid noise before thresholding, then bridge narrow dropouts."""
    h,w = scores.shape
    # SAM's decoder makes a square mask at one quarter of inference size.
    # Account for the different horizontal and vertical scales in source pixels.
    cell_x,cell_y = 4*w/size,4*h/size
    strong = strength == 2
    scale = .87 if strong else .48
    rx,ry = (max(2 if strong else 1,min(32,round(cell*scale))) for cell in (cell_x,cell_y))
    blurred = cv2.GaussianBlur(scores,(0,0),max(.55,rx*.45),sigmaY=max(.55,ry*.45))
    base = cv2.compare(blurred,threshold,cv2.CMP_GE)
    if min(h,w)>1:
        for cell in (cell_x,cell_y):
            radius = min(32,max(9 if strong else 6,round(cell*.85)))
            base = heal_bands(base,radius,strong).T
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rx+1,2*ry+1))
    closed = cv2.morphologyEx(base,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_REPLICATE)
    # Only heal gaps surrounded by foreground. Leave open contours and real
    # background between objects alone, even when they are close together.
    support = cv2.blur(base,(4*rx+1,4*ry+1))
    closed[support < (105 if strong else 138)] = 0
    result = cv2.medianBlur(cv2.bitwise_or(base,closed),3)
    if points:
        # Keep a deliberately marked hole or thin feature on its anchor.
        # Restore only the connected change touching the user's click.
        original = cv2.compare(scores,threshold,cv2.CMP_GE)
        changes = None
        for x,y,add in points:
            x,y = min(w-1,max(0,int(x))),min(h-1,max(0,int(y)))
            if original[y,x] != 255*add:
                continue
            if changes is None:
                changes = cv2.subtract(original,result),cv2.subtract(result,original)
            region = changes[0 if add else 1]
            # The center may survive as a single pixel while its neighbors
            # disappear. Protect the marked feature before antialiasing.
            for sy in range(max(0,y-1),min(h,y+2)):
                for sx in range(max(0,x-1),min(w,x+2)):
                    if region[sy,sx] == 255:
                        cv2.floodFill(region,None,(sx,sy),128)
        if changes is not None:
            result[changes[0]==128] = 255
            result[changes[1]==128] = 0
    if preserve_openings:
        from app.gaps import enclosed
        result[enclosed(scores,threshold)!=0] = 0
    else:
        fill_interiors(result,points,strong)
    return result


def fill_tiny_holes(alpha, points):
    """Match Pinholes.h for the optional original-file exporter."""
    h,w = alpha.shape
    scale = min(2.,max(.75,max(h,w)/1920.))
    n,ids,stats,_ = cv2.connectedComponentsWithStats((alpha<200).astype(np.uint8),connectivity=8)
    if n<=1:
        return alpha
    span = int(7*scale+.5)
    fill = (stats[:,4]<=int(24*scale*scale+.5)) & (np.maximum(stats[:,2],stats[:,3])<=span)
    fill[0] = False
    for edge in (ids[0],ids[-1],ids[:,0],ids[:,-1]):
        fill[edge] = False
    for x,y,add in points:
        if not add:
            fill[ids[int(y),int(x)]] = False
    if fill.any():
        fill &= np.bincount(ids[alpha<160],minlength=n)>0
        alpha[fill[ids]] = 255
    return alpha


def refine(scores, fx, strokes=(), rgb=None, points=(), feather_filter=None):
    threshold = fx.get("Threshold",128)
    cleanup = fx.get("Cleanup",0)
    if cleanup:
        m = clean_selection(scores,threshold,fx["Model size"],cleanup,points,
                            fx.get("Preserve openings",False))
    else:
        m = (scores >= threshold).astype(np.uint8)*255
    if fx.get("Remove specks"):
        m = remove_small(m, fx["Remove specks"])
    if fx.get("Fill holes"):
        from app.mask_quality import cleanup as polish
        m = polish(m,points,0,fx["Fill holes"],0,0)
    size = fx.get("Grow / shrink",0)
    if size:
        k = 2*abs(size)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        m = (cv2.dilate if size > 0 else cv2.erode)(m, kernel)
    if fx.get("Smooth"):
        m = cv2.threshold(cv2.GaussianBlur(m,(0,0),fx["Smooth"]),127,255,cv2.THRESH_BINARY)[1]
    if fx.get("Edge guide") and rgb is not None:
        m = guided_edges(m,rgb,fx["Edge guide"])
    if fx.get("Fill tiny holes"):
        m = fill_tiny_holes(m,points)
    paint(m, strokes)
    if fx.get("Feather"):
        m = feather_filter(m,fx["Feather"]) if feather_filter else cv2.GaussianBlur(m,(0,0),fx["Feather"])
    elif cleanup:
        m = cv2.GaussianBlur(m,(3,3),.6)
    if fx.get("Invert"):
        m = 255-m
    return cv2.convertScaleAbs(m, alpha=fx.get("Opacity %",100)/100)


def matte(cache, obj, i, rgb=None):
    scores = get(cache, obj.masks[str(i)])
    weight = obj.effects.get("Temporal %",0)/100
    if weight and str(i-1) in obj.masks and str(i+1) in obj.masks:
        before, after = [get(cache, obj.masks[str(j)]) for j in (i-1,i+1)]
        # Only blend uncertain pixels where both neighbors agree.
        use = (cv2.absdiff(before, after) < 36) & (scores > 30) & (scores < 225)
        avg = cv2.addWeighted(before,.5,after,.5,0)
        scores[use] = cv2.addWeighted(scores,1-weight,avg,weight,0)[use]
    prompt = obj.prompts.get(str(i),{})
    return refine(scores, obj.effects, prompt.get("strokes",[]), rgb, prompt.get("points",()))


def combine(cache, objects, index, shape, rgb=None):
    result = np.zeros(shape, np.uint8)
    for obj in objects:
        if str(index) in obj.masks:
            cv2.max(result, matte(cache,obj,index,rgb), dst=result)
    return result


def composite(rgb, mask, bg):
    a = mask[:,:,None].astype(np.float32)/255
    return (rgb*a + bg*(1-a) + .5).astype(np.uint8)


def preview(rgb, mask, view, opacity):
    if view == "Original":
        return rgb
    if view == "Matte":
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    if view in ("Overlay", "Compare"):
        tint = np.array([10, 99, 255], np.float32)
        overlay = composite(rgb, 255-cv2.convertScaleAbs(mask,alpha=opacity/100), tint)
        return overlay if view == "Overlay" else np.hstack([rgb,overlay])
    if view == "Transparency":
        y,x = np.ogrid[:mask.shape[0], :mask.shape[1]]
        bg = (((x//20 + y//20)%2)*35+57).astype(np.uint8)[:,:,None]
        return composite(rgb, mask, bg)
    return composite(rgb, 255-mask if view == "Background" else mask, 0)
