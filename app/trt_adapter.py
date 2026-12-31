"""Optional local encoder. Only the verified plan built on this workstation is trusted."""
import os,sys,hashlib
from pathlib import Path
import torch
from app.runtime import HOME
PLAN_SHA256="ccf6f9777da4992233b4e3a14304278b1c743ccc5b260ecf21076af413601c63"

class LocalEncoder(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        root=HOME/"bench-trt-10.12"
        blob=(root/"tiny384.plan").read_bytes()
        if hashlib.sha256(blob).hexdigest()!=PLAN_SHA256:
            raise ValueError("Unverified TensorRT plan")
        sys.path.insert(0,str(root))
        os.environ["PATH"]=os.pathsep.join([str(root/"tensorrt_libs"),str(Path(torch.__file__).parent/"lib"),os.environ["PATH"]])
        import tensorrt_bindings as trt
        self.logger=trt.Logger(trt.Logger.ERROR)
        self.runtime=trt.Runtime(self.logger)
        self.engine=self.runtime.deserialize_cuda_engine(blob)
        self.ctx=self.engine.create_execution_context()
        self.shapes=[tuple(self.engine.get_tensor_shape(n)) for n in "abc"]

    def forward(self,x):
        if not self.ctx or tuple(x.shape)!=(1,3,384,384):
            return self.base(x)
        x=x.float().contiguous()
        outputs=[torch.empty(s,device=x.device,dtype=torch.float32) for s in self.shapes]
        if (not all(self.ctx.set_tensor_address(n,v.data_ptr()) for n,v in zip(["image","a","b","c"],[x,*outputs]))
                or not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)):
            self.ctx=None
            return self.base(x)
        pos=[self.base.neck.position_encoding(v).to(v.dtype) for v in outputs]
        return {"vision_features":outputs[-1],"vision_pos_enc":pos,"backbone_fpn":outputs}
