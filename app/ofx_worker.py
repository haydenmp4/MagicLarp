"""Local inference for the Magic Larp OpenFX filter. No UI or network access."""
from collections import OrderedDict
import contextlib
import time
from app.runtime import HOME, model_path
import os
import struct
import sys
if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
import cv2
from app.mask_quality import Identity, refine_band, local_tolerance, cleanup as polish
import numpy as np
import torch
from app.segmentation import Engine, Settings
from app.refinement import refine, tolerance_threshold
from app.hybrid import inference_stride, verification_due, verify_crop
from app.hybrid import decode,Memory,PartRecovery,refine_region,preserve_edges,local_add
from app.points import decode_points, pixels

# RGB and alpha are top-down bytes. Time is relative to the selected reference.
HEADER = struct.Struct("<8i4d")
INDEX = struct.Struct("<i")


class CancelFrame(Exception):
    """The viewer has moved on to another frame or selection."""


def read_exact(reader, size):
    # Pipes may split a frame into multiple reads. A disconnected host
    # ends the session normally, including halfway through a frame.
    data = reader.read(size)
    if len(data)==size:
        return data
    chunks = bytearray(data)
    while len(chunks)<size:
        part = reader.read(size-len(chunks))
        if not part:
            raise EOFError
        chunks.extend(part)
    return chunks


def budget(name,default,low,high):
    try:
        return min(high,max(low,int(os.environ.get("MAGICLARP_"+name,default))))
    except ValueError:
        return default


def settings(size,cpu=False):
    name,size,_=decode(size)
    if name is None:
        name="Tiny" if size==384 and model_path("Tiny").is_file() else "Small"
    return Settings(model=name,size=size,cpu=cpu)


DEFAULTS=(30,50,1,1,0,0,4,55,10,0,50,50,0,0,0,0,0,0,70,0)
# chatter, consistency, recovery, adaptive, whole, edges, radius, detail,
# sharpness, hair, rejection, edge tolerance, motion, minimum, holes, black, white, sensitivity, flow confidence
class Tracker:
    """One active SAM iterator per effect, bounded compressed seek cache."""
    def __init__(self):
        self.engine = Engine()
        self.capacity = 96<<20
        self.source = "sam"
        self.options=DEFAULTS
        self.accuracy=5
        self.floor=None
        self.identity=Identity()
        self.confidence={}
        self.cache = OrderedDict()
        self.key = self.iterator = None
        self.cpu = False
        self.used = 0
        self.motion = self.flow = None
        self.missing = 0
        self.parts = PartRecovery()

    def reset(self):
        if self.iterator is not None:
            self.iterator.close()
            self.iterator = None
        self.identity=Identity()
        self.confidence.clear()
        self.cache.clear()
        self.used = 0
        self.motion = self.flow = None
        self.missing = 0
        self.parts = PartRecovery()

    def store(self, i, mask):
        # Native storage retains finished masks. Avoid synchronous PNG encoding
        # on every prediction in the shared live worker.
        data = mask if self.capacity < 96<<20 else cv2.imencode(".png",mask,[cv2.IMWRITE_PNG_COMPRESSION,1])[1]
        if i in self.cache:
            self.used -= self.cache.pop(i).nbytes
        self.confidence[i]=self.identity.confidence
        self.cache[i] = data
        self.used += data.nbytes
        while self.used > self.capacity and len(self.cache)>1:
            frame,expired=self.cache.popitem(last=False)
            self.used-=expired.nbytes
            self.confidence.pop(frame,None)

    def predict(self, key, target, fetch):
        if key != self.key:
            self.reset()
            self.key = key
        self.fetch = fetch
        if target in self.cache:
            self.source = "scores"
            return self.cache[target] if self.capacity < 96<<20 else cv2.imdecode(self.cache[target], cv2.IMREAD_GRAYSCALE)
        w,h,size,normalized = key
        points = pixels(normalized,w,h)
        direction = 1 if target>=0 else -1
        if self.iterator is not None and (self.direction != direction or abs(target)<abs(self.last)):
            self.iterator.close()
            self.iterator = None
        if self.iterator is None:
            self.direction = direction
            # A lazy range over the possible OFX offsets. Only fetch through
            # the requested frame. The engine retains a rolling attention window.
            order = range(0,direction*(2**31),direction)
            prompt={"points":points}
            if self.options[4]==6:
                prompt.update(rank=True,part=True,rgb=self.fetch(0))
            self.iterator = self.engine.predict(settings(key[2],self.cpu),
                lambda i:self.fetch(i), (w,h), order, prompt)
        while True:
            i, scores = next(self.iterator)
            self.last = i
            self.store(i,scores)
            if i == target:
                return scores

    def _warp(self, gray, gap):
        """Warp directly from the last AI frame, never from another warp."""
        _, old, scores = self.motion
        h,w = gray.shape
        if self.flow is None:
            self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST if self.key[2]%2048==384 else cv2.DISOPTICAL_FLOW_PRESET_FAST)
            self.grid = np.indices((h,w),np.float32)[::-1].transpose(1,2,0).copy()
        flow = self.flow.calc(gray,old,None)
        # Refresh the AI on large motion, low confidence, cuts and occlusion.
        if cv2.norm(flow,cv2.NORM_INF)>min(w,h)*.125:
            return None
        coords = flow + self.grid
        residual = cv2.absdiff(gray,cv2.remap(old,coords,None,cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_REPLICATE))
        # Noise or a cut elsewhere in the image shouldn't force inference
        # on every frame. Reject poor motion estimates on the subject itself.
        if cv2.mean(residual)[0]>(10 if gap<3 else 4):
            return None
        subject = cv2.remap(cv2.resize(scores,(w,h)),coords,None,cv2.INTER_LINEAR)
        selected = cv2.compare(subject,128,cv2.CMP_GE)
        if not cv2.countNonZero(selected) or cv2.mean(residual,mask=selected)[0]>12:
            return None
        if cv2.mean(subject,mask=selected)[0]<168 or (gap>=3 and cv2.mean(residual,mask=selected)[0]>5):
            return None
        sh,sw = scores.shape
        # Map pixel centres through the reduced motion field.
        coords += .5
        coords *= (sw/w,sh/h)
        coords -= .5
        return cv2.remap(scores,cv2.resize(coords,(sw,sh)),None,cv2.INTER_LINEAR)

    def query(self,patch,prompt):
        h,w=patch.shape[:2]
        it=self.engine.predict(settings(self.key[2],self.cpu),lambda _:patch,(w,h),range(1),prompt)
        try:return next(it)[1]
        finally:it.close()

    def tracked(self,target,img,scores,chatter,guard,recover):
        args = (target,img,scores,chatter,guard,recover)
        if not recover or self.key[2] < 2048:
            return self.identity.evaluate(*args)
        def repair(a):
            return self.parts.update(target,img,a,self.query)
        if isinstance(self.identity,Memory):
            scores = self.identity.evaluate(*args,repair=repair)
        else:
            scores = self.identity.evaluate(*args)
            if not self.identity.lost and not self.identity.cut:
                scores = repair(scores)
        if self.identity.lost or self.identity.cut:
            self.parts.previous = None
        return scores

    def detail(self,target,img,scores,points):
        query=self.query
        baseline=scores
        if isinstance(self.identity,Memory) and self.identity.level:
            if self.accuracy>=5 or not target or abs(target)%(6-self.accuracy)==0:
                scores=refine_region(self.identity,target,img,scores,query,points)
        if verification_due(target,self.accuracy) and not self.identity.lost:
            scores=verify_crop(img,scores,query,points)
        if scores is not baseline and self.key[2]>=2048:
            from app.gaps import protect_openings
            scores=protect_openings(baseline,scores)
        return scores

    def live(self, key, target, fetch):
        """Supply SAM an ordered stream of requested frames, including sparse seeks."""
        if key != self.key:
            self.reset()
            self.key = key
        if target in self.cache:
            self.source = "scores"
            return self.cache[target] if self.capacity < 96<<20 else cv2.imdecode(self.cache[target], cv2.IMREAD_GRAYSCALE)
        w,h,code,normalized = key
        name,size,level=decode(code)
        if size<=512 and not level:name=None  # retain faster motion-only previews
        direction = 1 if target>=0 else -1
        if self.iterator is not None and (self.direction != direction or abs(target)<=abs(self.last)):
            self.iterator.close()
            self.iterator = self.motion = None
            self.identity=Identity()
            self.missing=0
        current = fetch(target)
        gray = None
        self.source = "sam"
        chatter,guard,recover,adaptive,whole=self.options[:5]
        stride=inference_stride(size,self.accuracy,adaptive)
        if stride>1 and min(w,h)>=96:
            scale = min(1.,480/max(w,h))
            shape = (max(32,round(w*scale)),max(32,round(h*scale)))
            gray = cv2.cvtColor(cv2.resize(current,shape),cv2.COLOR_RGB2GRAY)
            gap=(target-self.motion[0])*direction if self.motion is not None else 0
            if self.identity.confidence>=self.options[18] and 0 < gap < stride:
                warped = self._warp(gray,gap)
                if warped is not None:
                    # Flow already comes from a trusted AI frame. Validate its appearance.
                    warped=self.tracked(target,current,warped,0,guard,recover)
                    self.source = "flow"
                    self.store(target,warped)
                    return warped
        # The engine indexes its attention state by iteration. Source times
        # are external, so a jump does not decode all the intervening frames.
        self.current = current
        try:
            if self.iterator is None:
                self.direction = direction
                if name:self.identity=Memory(level,self.options)
                elif code>=2048:self.identity.spill_guard=True
                observer=self.identity.observe if name else None
                self.current = fetch(0) if target else current
                from app.subject import subject_box
                restored=fetch.anchor() if target and hasattr(fetch,"anchor") else None
                prompt={"observe":observer}
                if restored is None:
                    box=None if whole==6 else subject_box(self.current,pixels(normalized,w,h),whole)
                    prompt.update(points=pixels(normalized,w,h),rank=True,whole=whole==1 or (bool(name) and whole==0),
                                  box=box,rgb=self.current,part=whole==6)
                self.iterator = self.engine.predict(settings(key[2],self.cpu),
                    lambda _:self.current,(w,h),range(2**31),prompt,
                    **({"seed":restored} if restored is not None else {}))
                _,scores = next(self.iterator)
                if level and restored is None and whole==0 and len(normalized)==1 and self.floor is None:
                    from app.subject import competing_object
                    click=pixels(normalized,w,h)[0]
                    split=competing_object(self.current,scores,click)
                    if split is not None:
                        box,negative=split
                        alternate=Memory(level,self.options)
                        candidate=self.engine.predict(settings(code,self.cpu),lambda _:self.current,
                            (w,h),range(2**31),{"points":[click,negative],"box":box,"observe":alternate.observe})
                        _,part=next(candidate)
                        l,t,r,b=box
                        overlap=cv2.countNonZero(cv2.compare(cv2.min(part[t:b+1,l:r+1],scores[t:b+1,l:r+1]),128,cv2.CMP_GE))
                        support=cv2.countNonZero(cv2.compare(scores[t:b+1,l:r+1],128,cv2.CMP_GE))
                        if (part[int(click[1]),int(click[0])]>=128 and part[negative[1],negative[0]]<128
                                and overlap>.34*support and overlap>.55*cv2.countNonZero(cv2.compare(part,128,cv2.CMP_GE))):
                            self.iterator.close()
                            self.iterator=candidate
                            self.identity=alternate
                            scores=part
                        else:candidate.close()
                if restored is not None:
                    scores=restored
                elif self.floor is not None:
                    # If joint prompts ignored the newest disconnected part,
                    # query it alone and retain only its clicked component.
                    prompts=pixels(normalized,w,h)
                    x,y,positive=prompts[-1]
                    if positive and scores[int(y),int(x)]<128 and self.floor[int(y),int(x)]<128:
                        single=self.engine.predict(settings(key[2],self.cpu),lambda _:self.current,
                            (w,h),range(1),{"points":[prompts[-1]]+[p for p in prompts if not p[2]]})
                        try:
                            _,part=next(single)
                            _,labels=cv2.connectedComponents((part>=128).astype(np.uint8))
                            region=labels[int(y),int(x)]
                            if region:
                                scores=cv2.max(scores,np.where(labels==region,part,0).astype(np.uint8))
                        finally:single.close()
                    from app.mask_quality import prompt_components,subtract_click
                    merged=(cv2.max(prompt_components(scores,prompts),self.floor) if positive
                            else subtract_click(self.floor,scores,prompts,self.current))
                    if positive and code>=2048:
                        merged=local_add(self.floor,merged,prompts[-1])
                    self.iterator.close()
                    self.iterator=self.engine.predict(settings(key[2],self.cpu),
                        lambda _:self.current,(w,h),range(2**31),{"observe":observer},seed=merged)
                    next(self.iterator)
                    # Preserve neural uncertainty for subsequent tolerance changes.
                    # The final clamp below remains authoritative on this edit.
                    scores=np.where((scores>=128)!=(merged>=128),merged,scores) if code>=2048 else merged
                elif normalized:
                    from app.mask_quality import prompt_components
                    scores=prompt_components(scores,pixels(normalized,w,h))
                scores=self.identity.evaluate(0,self.current,scores,chatter,guard,recover)
                if (level or self.accuracy>5) and self.floor is None and restored is None:
                    scores=self.detail(0,self.current,scores,pixels(normalized,w,h))
                if recover and code>=2048:
                    self.parts.update(0,self.current,scores,self.query)
                self.store(0,scores)
                self.current = current
            if target:
                _,scores = next(self.iterator)
                if recover and gray is not None and self.motion and 0<gap<=3 and self.identity.confidence>=75:
                    # Only repair a collapse if an independent appearance-checked
                    # warp still explains the visible region in this image.
                    if cv2.countNonZero(cv2.compare(scores,128,cv2.CMP_GE))<.3*cv2.countNonZero(cv2.compare(self.motion[2],128,cv2.CMP_GE)):
                        repair=self._warp(gray,gap)
                        if repair is not None:scores=repair
                scores=self.tracked(target,current,scores,chatter,guard,recover)
                if level or self.accuracy>5:scores=self.detail(target,current,scores,())
                self.store(target,scores)
                # The anchor is replayed on restart and resets Identity.lost.
                # Count missing *requested* frames independently of that replay.
                self.missing=self.missing+1 if self.identity.lost else 0
                if recover and self.missing%8==1 and not self.identity.cut and not name:
                    # Restart with the trusted anchor instead of training on the obstruction.
                    self.iterator.close()
                    self.iterator=None
            self.last = target
            self.motion = (target,gray,scores) if gray is not None and self.identity.confidence>=self.options[18] else None
            return scores
        finally:
            self.current = None


@torch.inference_mode()
def gpu_blur(alpha,sigma):
    import torch.nn.functional as F
    radius=3*sigma
    a=torch.from_numpy(alpha).to(device="cuda",dtype=torch.float32)[None,None]
    weights=torch.from_numpy(cv2.getGaussianKernel(2*radius+1,sigma,cv2.CV_32F)).cuda()
    a=F.conv2d(F.pad(a,(radius,radius,0,0),"reflect"),weights.view(1,1,1,-1))
    a=F.conv2d(F.pad(a,(0,0,radius,radius),"reflect"),weights.view(1,1,-1,1))
    return a[0,0].round().clamp_(0,255).byte().cpu().numpy()


class Sessions:
    """One serialized model per quality, independent iterator and score LRU per node."""
    def __init__(self):
        self.nodes=OrderedDict()
        self.engines=OrderedDict()
        self.max_nodes=budget("SESSIONS",4,1,12)
        self.cache_mb=budget("SCORES_MB",96,4,512)
        self.cap=None

    def prefer_cpu(self,code):
        if self.cap is None:return False
        free,_=torch.cuda.mem_get_info()
        usable=min(self.cap,free+torch.cuda.memory_reserved()-(768<<20))
        name,res,_=decode(code)
        required={"Large":2020,"Base Plus":1100}.get(name,800 if res>=768 else 570)
        return usable < (required<<20)

    def acquire(self,session,size):
        node=self.nodes.pop(session,None)
        if node and node.code!=size:
            node.reset()
            node=None
        if node is None:
            if len(self.nodes)>=self.max_nodes:
                self.nodes.popitem(last=False)[1].reset()
            node=Tracker()
            node.code=size
            node.capacity=min(95<<20,(self.cache_mb<<20)//self.max_nodes)
            name,res,_=decode(size)
            slot=res+2048*((size//2048)&7)
            # On an 8 GB card don't retain two high-capacity models while
            # Resolve is alive. Retire dependent iterators before their weights.
            heavy=lambda k:k//2048 in (3,4)
            for old in list(self.engines):
                if old!=slot and (heavy(slot) or heavy(old) or len(self.engines)>=2):
                    victim=self.engines.pop(old)
                    for sid,t in list(self.nodes.items()):
                        if t.engine is victim:
                            self.nodes.pop(sid).reset()
                    victim.release()
            node.engine=self.engines.setdefault(slot,Engine())
            node.cpu=node.engine.config.cpu if node.engine.config else self.prefer_cpu(size)
        self.nodes[session]=node
        # Bound inactive model variants even when quality is changed repeatedly.
        for k in list(self.engines):
            if all(t.engine is not self.engines[k] for t in self.nodes.values()):
                self.engines.pop(k).release()
        return node

    def close(self):
        for node in self.nodes.values():
            node.reset()
        self.nodes.clear()
        self.engines.clear()


def queued(reader):
    """Check the private Windows pipe without consuming a render request."""
    if sys.platform!="win32" or reader is not getattr(getattr(sys.stdin,"buffer",None),"raw",None):
        return False
    import ctypes,msvcrt
    count=ctypes.c_ulong()
    pipe=ctypes.c_void_p(msvcrt.get_osfhandle(reader.fileno()))
    ok=ctypes.windll.kernel32.PeekNamedPipe(pipe,None,0,None,ctypes.byref(count),None)
    return not ok or count.value>0


def prepare_engine(reader,sessions,size):
    """Best effort only. No source frames, interactive state or protocol output."""
    if sessions.nodes or queued(reader):return
    slot=size%16384
    try:
        _,_,level=decode(size)
        # Replace only an unused speculative model if Quality was changed.
        for old in list(sessions.engines):
            if old!=slot:sessions.engines.pop(old).release()
        config=settings(size,sessions.prefer_cpu(size))
        engine=sessions.engines.setdefault(slot,Engine())
        engine.load(config)
        if queued(reader):return
        if level:
            from app.subject import detector
            detector()
        if engine.device!="cuda" or queued(reader) or sessions.prefer_cpu(size):return
        # Exercise the real encoder/decoder once to pay CUDA's lazy kernel
        # initialization cost before the user clicks. Discard the local state.
        sample=np.zeros((96,96,3),np.uint8)
        sample[24:72,24:72]=180
        prediction=engine.predict(config,lambda _:sample,(96,96),range(1),{"points":[[48,48,1]]})
        try:next(prediction)
        finally:prediction.close()
    except Exception:
        # A warm-up failure must not prevent real jobs or CPU fallback.
        sessions.engines.pop(slot,None)
        if torch.cuda.is_available():torch.cuda.empty_cache()


def serve(reader, writer):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    tracker = Tracker()
    sessions=Sessions()
    previous_fraction=None
    if torch.cuda.is_available():
        previous_fraction=torch.cuda.get_per_process_memory_fraction(0)
        total=torch.cuda.get_device_properties(0).total_memory
        cap=budget("VRAM_MB",3072,512,65536)*1048576
        free,_=torch.cuda.mem_get_info()
        cap=min(cap,max(512<<20,free-(1024<<20)))
        sessions.cap=min(cap,int(previous_fraction*total))
        torch.cuda.set_per_process_memory_fraction(min(previous_fraction,.85,cap/total),0)
    if __name__=="__main__" and len(sys.argv)==2:
        size=int(sys.argv[1])
        if size%2048 in (384,512,768,1024):
            try:
                sessions.engines.setdefault(size%16384,Engine()).load(settings(size,sessions.prefer_cpu(size)))
            except Exception:
                sessions.engines.clear()
    try:
        process_requests(reader,writer,tracker,sessions)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    finally:
        sessions.close()
        tracker.reset()
        if previous_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(previous_fraction,0)


def process_requests(reader, writer, legacy, sessions):
    profile=budget("PROFILE",0,0,1)
    while True:
        raw = read_exact(reader,HEADER.size)
        w,h,target,size,grow,feather,reference,tracking,x,y,nx,ny = HEADER.unpack(raw)
        if tracking==-37 and w==h==0:
            prepare_engine(reader,sessions,size)
            continue
        start=time.perf_counter()
        transfer=0.
        tracker=legacy
        if tracking>=4:
            tracker=sessions.acquire((tracking-4)//2,size)
            tracking=2 if tracking&1 else 0
        if not tracking or getattr(tracker,"reference",None) != reference:
            tracker.reset()
            tracker.reference = reference
        if not (0 < w <= 8192 and 0 < h <= 8192):
            raise ValueError("Invalid OFX frame size")
        # Legacy hosts send one or two points in the header. New hosts use
        # x=-2 and y=payload length, followed by the full project selection.
        restore=x == -5 and target!=0 and size>=2048
        enhanced = x == -4 or restore
        floor=None
        options=DEFAULTS
        accuracy=5
        if enhanced:
            x=-2
        if x == -2:
            if not y.is_integer() or y<=0 or (not enhanced and y%13):
                raise ValueError("Invalid OFX selection size")
            raw_points = read_exact(reader,int(y))
            if enhanced:
                raw_points,raw_options=raw_points.split(b"|",1)
                raw_options,sep,prior=raw_options.partition(b"|")
                if sep:
                    if len(prior)!=w*h or target:raise ValueError("Invalid Add baseline")
                    floor=np.frombuffer(prior,np.uint8).reshape(h,w)
                options=tuple(map(int,raw_options.split(b",")))
                if len(options)==21:
                    options,accuracy=options[:-1],options[-1]
                    if not 1<=accuracy<=10:raise ValueError("Accuracy outside 1-10")
                if len(options)==18:options+=(70,)
                if len(options)==19:options+=(0,)
                if len(options)!=len(DEFAULTS):raise ValueError("Invalid refinement settings")
            points = decode_points(raw_points)
        else:
            points = ((x,y,1),)
            if nx>=0:
                points += ((nx,ny,0),)
        # The unused legacy negative X slot carries the cleanup choice in 1.3.
        cleanup = int(nx) if x == -2 and nx in (0,1,2) else 1
        if tracker.accuracy!=accuracy or tracker.options[:5]!=options[:5] or tracker.options[18]!=options[18]:
            tracker.reset()
        tracker.options=options
        tracker.accuracy=accuracy
        tracker.floor=floor
        key = w,h,size,points
        model,size,level=decode(size)
        # -3 is the previous cancellable protocol. -100..-200 also carry tolerance.
        extended = x == -2 and -200 <= ny <= -100
        tolerance = int(-100-ny) if extended else 50
        cancellable = extended or (x == -2 and ny == -3)
        chatter,guard,recover,adaptive,whole,edges,radius,detail,sharp,hair,reject,edge_tol,blur,minimum,holes,black,white,sensitivity=options[:18]
        snap=enhanced and cleanup and not grow and size>=512
        thin=options[19] if enhanced and cleanup and not grow else 0
        if size==384 and thin<=80:thin=0
        guided=edges or hair or sensitivity or snap or thin or (enhanced and not target and not points[-1][2])
        original=None
        def fetch(index):
            nonlocal transfer,original
            if index==target and original is not None:
                return original
            tk=time.perf_counter()
            writer.write((b"G" if cancellable else b"F")+INDEX.pack(index))
            writer.flush()
            if cancellable:
                reply = read_exact(reader,1)
                if reply==b"C":
                    raise CancelFrame
                if reply!=b"D":
                    raise ValueError("Unexpected frame response")
            rgb=np.frombuffer(read_exact(reader,w*h*3),np.uint8).reshape(h,w,3)
            if guided and index==target:
                original=rgb
            transfer+=time.perf_counter()-tk
            return rgb
        if restore:
            def saved_anchor():
                writer.write(b"A")
                writer.flush()
                reply=read_exact(reader,1)
                if reply==b"C":raise CancelFrame
                if reply==b"N":return None
                if reply!=b"D":raise ValueError("Invalid anchor response")
                return np.frombuffer(read_exact(reader,w*h),np.uint8).reshape(h,w)
            fetch.anchor=saved_anchor
        try:
            try:
                predict = tracker.live if tracking==2 or ((model or accuracy!=5) and target==0) else tracker.predict
                mask = predict(key,target,fetch)
            except Exception as error:
                # Hydra can wrap CUDA allocation failures during model creation.
                cause=error
                while cause.__cause__ is not None:cause=cause.__cause__
                if tracker.cpu or not isinstance(cause,torch.cuda.OutOfMemoryError):
                    raise
                tracker.reset()
                tracker.cpu = True
                # Other iterators may still own this model.
                tracker.engine=Engine()
                torch.cuda.empty_cache()
                mask = predict(key,target,fetch)
            # A score-cache hit still needs the image for guided refinement.
            # Keep that read cancellable and reuse the inference input otherwise.
            if guided and original is None:
                original=fetch(target)
        except CancelFrame:
            tracker.reset()
            continue
        inferred=time.perf_counter()
        def feather_filter(a,sigma):
            if not tracker.cpu and sigma>=4 and min(a.shape)>3*sigma and a.size>=200000 and torch.cuda.is_available():
                try:
                    return gpu_blur(a,sigma)
                except RuntimeError:
                    torch.cuda.empty_cache()
            return cv2.GaussianBlur(a,(0,0),sigma)
        marked=pixels(points,w,h) if target==0 else ()
        if sensitivity:
            mask=local_tolerance(mask,original,marked,sensitivity,reject,tolerance)
        alpha = refine(mask,{"Grow / shrink":grow,"Feather":0 if guided else feather,
                             "Threshold":tolerance_threshold(tolerance), "Cleanup":cleanup,"Model size":size,"Preserve openings":bool(model)},
                       points=marked,feather_filter=feather_filter)
        if edges or hair:
            alpha=refine_band(alpha,original,mask,radius,detail,sharp,hair,reject,edge_tol,blur)
        if level and cleanup==1 and not grow and thin:
            alpha=preserve_edges(alpha,mask,tolerance_threshold(tolerance),thin)
        if minimum or holes or black or white:
            alpha=polish(alpha,marked,minimum,holes,black,white)
        if snap and not level:
            from app.mask_quality import snap_corners
            alpha=snap_corners(alpha,original,size,edges or hair)
        if thin:
            from app.mask_quality import separate_details
            if model and thin<=80:
                # Only reopen connected negative space. Avoid growing a similar
                # coloured background object outside the neural silhouette.
                gaps=separate_details(alpha.copy(),original,mask,size,thin,marked)
                alpha=cv2.min(alpha,gaps)
            else:
                detail_alpha=separate_details(alpha,original,mask,size,thin,marked)
                if model:
                    # Even high detail cannot grow into unsupported background
                    # solely because its local colour resembles the subject.
                    support=cv2.dilate(cv2.compare(mask,80,cv2.CMP_GE),None,iterations=2)
                    detail_alpha=cv2.min(detail_alpha,cv2.max(alpha,support))
                alpha=detail_alpha
            if model:
                from app.contours import trace_outline
                cell=max(2,min(14,round(4*max(h,w)/size)))
                alpha=trace_outline(alpha,original,cell,thin,marked)
                if cleanup==1:
                    from app.gaps import recover_gaps
                    alpha=recover_gaps(alpha,original,mask,tolerance_threshold(tolerance),cell,thin,marked,holes)
        if guided and feather:alpha=feather_filter(alpha,feather)
        if enhanced and marked:
            from app.mask_quality import prompt_components,subtract_click
            if marked[-1][2]:
                alpha=prompt_components(alpha,marked)
                if floor is not None:
                    alpha=local_add(floor,alpha,marked[-1]) if model else cv2.max(alpha,floor)
            elif floor is not None:
                alpha=subtract_click(floor,alpha,marked,original)
            else:
                alpha=prompt_components(alpha,marked)
                if alpha[int(marked[-1][1]),int(marked[-1][0])]:
                    alpha=subtract_click(alpha,alpha,marked,original)
            if floor is not None:
                alpha=(cv2.max if marked[-1][2] else cv2.min)(floor,alpha)
            tracker.floor=None
        refined=time.perf_counter()
        writer.write(b"S"+bytes([tracker.confidence.get(target,100)]) if enhanced else b"M")
        writer.write(memoryview(np.ascontiguousarray(alpha)))
        writer.flush()
        if profile:
            with (HOME/"worker-times.csv").open("a") as f:
                print(os.getpid(),size,tracker.source,1000*transfer,1000*(inferred-start-transfer),
                      1000*(refined-inferred),1000*(time.perf_counter()-refined),
                      torch.cuda.memory_allocated()//1048576 if torch.cuda.is_available() else 0,sep=",",file=f)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        # Avoid Python read-ahead so PeekNamedPipe sees pending interactive jobs.
        serve(sys.stdin.buffer.raw if sys.platform=="win32" else sys.stdin.buffer,sys.__stdout__.buffer)
