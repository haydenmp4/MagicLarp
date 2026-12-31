"""Local inference benchmark. Run with python -m tests.perf [trt]."""
import os
os.environ['TQDM_DISABLE']='1'
os.environ['MAGICLARP_TRT']='0'
import time, sys, statistics
import numpy as np
import torch
from tests.continuity import shot
from app.segmentation import Engine, Settings

def benchmark():
    torch.set_num_threads(4)
    for name,size in [('Small',512),('Tiny',512),('Tiny',384)]:
        for dtype in (torch.bfloat16,torch.float16):
            model=Engine()
            try:
                start=time.perf_counter()
                model.load(Settings(name,size))
                torch.cuda.synchronize()
                load=time.perf_counter()-start
                torch.cuda.reset_peak_memory_stats()
                latencies=[]
                ious=[]
                stream=model._predict(shot,(480,270),range(45),{'points':[[90,132,1]]},None,dtype)
                y,x=np.ogrid[:270,:480]
                with torch.cuda.device(0):
                    for i in range(45):
                        a=torch.cuda.Event(enable_timing=True)
                        b=torch.cuda.Event(enable_timing=True)
                        a.record()
                        idx,scores=next(stream)
                        b.record()
                        b.synchronize()
                        if i>=5:
                            latencies.append(a.elapsed_time(b))
                            expected=(x-90-i*2)**2+(y-132)**2<=43**2
                            ious.append(np.sum(expected & (scores>127))/np.sum(expected | (scores>127)))
                stream.close()
                print(name,size,dtype,'load s',round(load,3),'GPU stream ms',round(statistics.mean(latencies),3),
                      'IoU',round(np.mean(ious),5),'peak allocated MB',torch.cuda.max_memory_allocated()//1048576,flush=True)
            except Exception as e:
                print(name,size,dtype,str(e)[:320],flush=True)
            finally:
                model.release()

if __name__=='__main__':
    benchmark()
