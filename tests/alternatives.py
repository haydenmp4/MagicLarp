"""Isolated local comparison. No ONNX dependency in the plugin."""
import sys,time,cv2,numpy as np,torch
from app.runtime import HOME,valid

def compare():
    torch.set_num_threads(4)
    d=HOME/'compare-v2'
    sys.path.insert(0,str(d))
    import onnxruntime as ort
    assert valid(d/'rvm.onnx','88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828')
    c=cv2.VideoCapture(str(HOME/'Big_City_Life.webm'))
    frames=[]
    for i in range(85):
        frames.append(cv2.cvtColor(cv2.resize(c.read()[1],(480,272)),cv2.COLOR_BGR2RGB))
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(d/'rvm.onnx'),options,providers=['CPUExecutionProvider'])
    rec=[np.zeros((1,1,1,1),np.float32)]*4
    pos=[(344,122),(370,125),(400,120),(411,130),(443,125),(435,132)]
    neg=[(183,200),(250,130),(286,153),(272,141),(284,134),(291,129),(300,130),(360,110)]
    hits=[];leaks=[]
    start=time.perf_counter()
    for i,frame in enumerate(frames):
        vals=[frame.transpose(2,0,1)[None].astype('float32')/255,*rec,np.array([.5],np.float32)]
        _,a,*rec=session.run(None,{v.name:x for v,x in zip(session.get_inputs(),vals)})
        if not i%12:
            k=i//12
            if k<len(pos):hits.append(int(a[0,0,pos[k][1],pos[k][0]]>.5))
            leaks.append(int(a[0,0,neg[k][1],neg[k][0]]>.5))
    print('RVM CPU fps',85/(time.perf_counter()-start),hits,leaks,flush=True)
    del session
    from torchvision.models.optical_flow import raft_small
    path=HOME/'models/raft_small_C_T_V2-01064c6d.pth'
    assert valid(path,'01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27')
    model=raft_small(weights=None).eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.cuda()
    gray=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames]
    grid=np.indices(gray[0].shape,np.float32)[::-1].transpose(1,2,0)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    cv2.setNumThreads(2)
    def tensor(i):
        return torch.from_numpy(frames[i]).cuda().permute(2,0,1)[None].float()/127.5-1
    for name,fn in [('DIS',lambda i:dis.calc(gray[i],gray[i-1],None)),
                    ('RAFT Small',lambda i:model(tensor(i),tensor(i-1),num_flow_updates=6)[-1][0].permute(1,2,0).cpu().numpy())]:
        fn(1)
        timings=[];err=[]
        for i in range(1,85):
            start=time.perf_counter()
            flow=fn(i)
            timings.append(time.perf_counter()-start)
            err.append(cv2.absdiff(gray[i],cv2.remap(gray[i-1],flow+grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)).mean())
        print(name,'median ms',1000*np.median(timings),'gray residual',np.mean(err),flush=True)
if __name__=='__main__':
    with torch.inference_mode():compare()
