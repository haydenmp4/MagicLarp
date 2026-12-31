"""Optional isolated TensorRT 10.12 image encoder test. No runtime dependency."""
import os,sys,time,warnings
from pathlib import Path
os.environ['MAGICLARP_TRT']='0'
import torch
from app.runtime import HOME
from app.segmentation import Settings,Engine
from tests.continuity import shot
root=HOME/'bench-trt-10.12'
sys.path.insert(0,str(root))
os.environ["PATH"]=os.pathsep.join([str(root/'tensorrt_libs'),str(Path(torch.__file__).parent/'lib'),os.environ['PATH']])
import tensorrt_bindings as trt

class Encoder(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,x):
        return tuple(self.net(x)['backbone_fpn'])

@torch.no_grad()
def bench():
    torch.set_num_threads(4)
    model=Engine()
    model.load(Settings("Tiny",384))
    x=torch.from_numpy(shot(0)).cuda().permute(2,0,1)[None].float()/255
    x=torch.nn.functional.interpolate(x,(384,384),mode="bilinear")
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    encoder=Encoder(model.predictor.image_encoder).eval()
    logger=trt.Logger(trt.Logger.ERROR)
    runtime=trt.Runtime(logger)
    plan=root/'tiny384.plan'
    if not plan.exists():
        onnx=root/'tiny384.onnx'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.onnx.export(encoder,x,str(onnx),input_names=['image'],output_names=['a','b','c'],opset_version=17)
        builder=trt.Builder(logger)
        network=builder.create_network(0)
        parser=trt.OnnxParser(network,logger)
        if not parser.parse(onnx.read_bytes()):
            raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        config=builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        config.builder_optimization_level=1
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,256<<20)
        start=time.perf_counter()
        data=builder.build_serialized_network(network,config)
        assert data
        print('Build seconds',time.perf_counter()-start,flush=True)
        plan.write_bytes(bytes(data))
    engine=runtime.deserialize_cuda_engine(plan.read_bytes())
    ctx=engine.create_execution_context()
    out=[torch.empty(tuple(engine.get_tensor_shape(n)),device="cuda") for n in 'abc']
    for n,t in zip(['image','a','b','c'],[x,*out]):
        assert ctx.set_tensor_address(n,t.data_ptr())
    def run():
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    ref=encoder(x)
    for name,action in [('TensorRT',run),('FP16',lambda:encoder(x)),('BF16',lambda:encoder(x))]:
        with torch.autocast('cuda',dtype=torch.bfloat16 if name=='BF16' else torch.float16):
            for _ in range(10):action()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):action()
            end.record()
            end.synchronize()
            print(name,'encoder ms',start.elapsed_time(end)/100,flush=True)
    print('TRT feature cosine', [torch.cosine_similarity(a.flatten(),b.flatten(),dim=0).item() for a,b in zip(ref,out)])
if __name__=='__main__':
    bench()
