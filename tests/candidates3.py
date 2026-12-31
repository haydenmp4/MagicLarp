"""Optional, isolated experiments. No remote loading or downloads during evaluation."""
from tests.compare3 import *
from torch.nn import functional as F
os.environ['HF_HUB_OFFLINE']='1'
def vos(name):
    cut=name=='cutie'
    src='Cutie-ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a' if cut else 'XMem-f3b841d50df058910bbf690229ddc15fb1aef7d6'
    sys.path.insert(0,str(D/src))
    weight=D/('cutie-base-mega.pth' if cut else 'XMem.pth')
    assert valid(weight,'9c05402ee36d3a356fb72715d263ba7e1ea06ad3bada48c1306491792da43023' if cut else
                 '27776291d2f0639b4e6b372a67651579b51180aa4d8f8f89bbff2dcc09ebf6f9')
    if cut:
        from cutie.model.utils import resnet
        from cutie.model.cutie import CUTIE
        from cutie.inference.inference_core import InferenceCore
        from omegaconf import OmegaConf
        cfg=OmegaConf.load(D/src/'cutie/config/eval_config.yaml')
        cfg.model=OmegaConf.load(D/src/'cutie/config/model/base.yaml')
        cfg.mem_every=5
        cfg.use_long_term=True
    else:
        from model import resnet
        from model.network import XMem
        from inference.inference_core import InferenceCore
        cfg=dict(mem_every=5,deep_update_every=-1,top_k=30,enable_long_term=True,
                 enable_long_term_count_usage=True,min_mid_term_frames=5,max_mid_term_frames=10,
                 num_prototypes=128,max_long_term_elements=10000)
    # Full official state already contains the backbone. Skip ImageNet download.
    for attr in ('resnet18','resnet50'):
        fn=getattr(resnet,attr)
        setattr(resnet,attr,lambda fn=fn,**kw:fn(**{**kw,'pretrained':False}))
    model=(CUTIE(cfg) if cut else XMem(cfg)).eval()
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
    model.cuda()
    core=None
    def step(img,clip,i):
        nonlocal core
        im=torch.from_numpy(img).cuda().permute(2,0,1).float()/255
        if not cut:
            im=(im-im.new_tensor([.485,.456,.406])[:,None,None])/im.new_tensor([.229,.224,.225])[:,None,None]
        if i==0:
            core=InferenceCore(model,cfg)
            a=seed(clip,i)
            gt=torch.from_numpy(a>127).cuda()
            if cut:core.step(im,gt.long(),objects=[1])
            else:
                core.set_all_labels([1])
                core.step(im,gt[None].float(),[1])
            return a
        return core.step(im)[1].mul(255).round().byte().cpu().numpy()
    return step

def seed(clip,i):
    return cv2.imread(str(D/os.getenv('ML_SEED','old')/f'{clip}-{i}.png'),0)

def extra(name):
    from transformers import VitMatteForImageMatting, Dinov2Model
    if name=='vit':
        net=VitMatteForImageMatting.from_pretrained(str(D/'vitmatte-small-composition-1k')).eval().cuda()
    elif name=='dino':
        net=Dinov2Model.from_pretrained(str(D/'dinov2-small')).eval().cuda()
    else:
        sys.path.insert(0,str(D))
        from BiRefNet_lite.birefnet import BiRefNet
        from BiRefNet_lite.BiRefNet_config import BiRefNetConfig
        from safetensors.torch import load_model
        net=BiRefNet(BiRefNetConfig(bb_pretrained=False))
        load_model(net,str(D/'BiRefNet_lite/model.safetensors'))
        net=net.cuda().eval()
    anchor=None
    def step(img,clip,i):
        nonlocal anchor
        h,w=img.shape[:2]
        x=torch.from_numpy(img).cuda().permute(2,0,1)[None].float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        if name=='vit':
            a=(seed(clip,i)>127).astype('float32')
            tri=(cv2.dilate(a,None,iterations=5)+cv2.erode(a,None,iterations=5))*.5
            x=torch.cat([x,torch.from_numpy(tri).cuda()[None,None]],dim=1)
            pred=net(F.pad(x,(0,-w%32,0,-h%32))).alphas[:,:,:h,:w]
        elif name=='dino':
            embeds=net(F.interpolate(x,(336,588),mode='bilinear')).last_hidden_state[:,1:,:]
            vec=F.normalize(embeds[0],dim=1)
            if not i:
                a=seed(clip,i)
                mask=torch.from_numpy(cv2.resize(a,(42,24),interpolation=cv2.INTER_AREA)>127).flatten().cuda()
                anchor=vec,mask
                return a
            top=(vec@anchor[0].T).topk(5,1).indices
            pred=anchor[1][top].float().mean(1).reshape(1,1,24,42)
        else:
            pred=net(F.interpolate(x,(1024,1024),mode='bilinear'))[-1].sigmoid()
        return (F.interpolate(pred,(h,w),mode='bilinear')[0,0]*255).round().byte().cpu().numpy()
    return step

def matting():
    from omegaconf import OmegaConf
    from safetensors.torch import load_model
    sys.path.insert(0,str(D/'MatAnyone-e5ddc534c1fff9bb9e54cf476095d29071b7cb4f'))
    from matanyone.model.matanyone import MatAnyone
    from matanyone.inference.inference_core import InferenceCore
    folder=D/'mat_official'
    assert valid(folder/'model.safetensors','07f2a00683e6aec3d62f1cb0b13b7bbe45622d06355443f2861767074a6ec7b1')
    cfg=OmegaConf.create(json.loads((folder/'config.json').read_text())['cfg'])
    cfg.model.pretrained_resnet=False
    net=MatAnyone(cfg,single_object=True)
    load_model(net,str(folder/'model.safetensors'))
    net=net.cuda().eval()
    core=None
    def step(img,clip,i):
        nonlocal core
        x=torch.from_numpy(img).cuda().permute(2,0,1).float()/255
        if not i:
            core=InferenceCore(net)
            a=torch.from_numpy(seed(clip,0)).cuda().float()
            core.step(x,a,objects=[1])
            for _ in range(5):out=core.step(x,first_frame_pred=True)
        else:out=core.step(x)
        return core.output_prob_to_mask(out).mul(255).round().byte().cpu().numpy()
    return step

if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode():
        for name in sys.argv[1:]:
            fn=matting() if name=="matanyone" else vos(name) if name in ('xmem','cutie') else extra(name)
            run(name+os.getenv('ML_SUFFIX',''),limit=int(os.getenv('ML_LIMIT',20)),external=fn)
            del fn
            torch.cuda.empty_cache()
