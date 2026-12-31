"""Local point checks on existing DAVIS frames. No sources are downloaded."""
import zipfile,cv2,torch,numpy as np
from app.runtime import HOME
from unittest.mock import patch
from tests.detail3 import infer,point,worker

CASES=[
    ('lab-coat',(335,207),[(340,170),(326,225),(352,233)],[(357,129),(353,288),(386,200)]),
    ('dance-twirl',(582,145),[(570,149),(589,136)],[(581,105),(597,197),(552,177)]),
    ('dance-twirl',(417,156),[(398,159),(433,160)],[(411,94),(463,160),(422,298)]),
    ('dance-twirl',(333,56),[(324,51),(340,72)],[(329,25),(327,106),(298,49)])]

def evaluate():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    sessions=worker.Sessions()
    with zipfile.ZipFile(HOME/'compare-v3/DAVIS.zip') as z:
        for mode in (0,6):
            for name,(x,y),pos,neg in CASES:
                f=z.read('DAVIS/JPEGImages/480p/'+name+'/00000.jpg')
                im=cv2.cvtColor(cv2.imdecode(np.frombuffer(f,np.uint8),1),cv2.COLOR_BGR2RGB)
                options=worker.DEFAULTS[:4]+(mode,)+worker.DEFAULTS[5:]
                with patch.object(worker,'DEFAULTS',options):
                    mask=infer(sessions,im,21248,point(im,x,y),0,seq=x)
                hits=sum(int(mask[v,u]>127) for u,v in pos)
                leaks=sum(int(mask[v,u]>127) for u,v in neg)
                print(mode,name,x,cv2.boundingRect((mask>127).astype('uint8')),
                      'selected',int(mask[y,x]>127),'hits',hits,'leaks',leaks,flush=True)
                if mode==6:
                    assert mask[y,x]>127 and hits==len(pos) and leaks==0,(name,x,hits,leaks)
    sessions.close()

if __name__=='__main__':evaluate()
