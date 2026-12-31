"""Count actual encoder invocations, including the additional crop checks."""
import time
import torch,cv2
from app.ofx_worker import Tracker,settings
from tests.continuity import shot

def benchmark():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    tracker=Tracker()
    code=4608
    tracker.engine.load(settings(code))
    calls=[]
    hook=tracker.engine.predictor.image_encoder.register_forward_hook(lambda *_:calls.append(1))
    key=(480,270,code,((90/480,132/270,1),))
    try:
        for accuracy in (1,5,6,7,8,9,10):
            tracker.reset()
            tracker.accuracy=accuracy
            calls.clear()
            t=time.perf_counter()
            hits=0
            for i in range(16):
                a=tracker.live(key,i,shot)
                hits+=int(a[132,90+2*i]>127 and a[132,365]<128)
            count=len(calls)
            tracker.live(key,15,shot)
            assert len(calls)==count
            print(accuracy,count,hits,round(time.perf_counter()-t,3),flush=True)
            if accuracy==10:assert count>=32 and hits==16
    finally:
        hook.remove()
        tracker.reset()
        tracker.engine.release()
if __name__=='__main__':benchmark()
