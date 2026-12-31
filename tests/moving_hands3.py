"""CC0 motion clips. Fixed probes at frames 12, 18, 24, 30, 36 and 42."""
from tests.detail3 import *

def motion(name,code):
    session=worker.Sessions()
    for seq,(clip,sha,tips,bg) in enumerate([
        ('Snapping_fingers.ogv','ea32549ee2def8cc2689ce28a06ad9ffdbf7535a997d306e6294d56acea5dd15',
         [(213,81),(216,81),(217,85),(210,87),(149,54),(151,54)],(239,72)),
        ('Hand_rubbing.webm','64d88c3e468f379bdf4b304cee9161f19e75df3b12fd2df9004aa75e8c324c31',
         [(224,79),(143,122),(92,103),(119,103),(116,98),(115,96)],(121,46))]):
        assert valid(D/clip,sha)
        stream=cv2.VideoCapture(str(D/clip))
        hits=[];leaks=[]
        for i in range(43):
            ok,img=stream.read()
            assert ok
            if i<12 or (i-12)%3:continue
            img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            if i==12:
                p=point(img,277,205) if not seq else point(img,497,131)
            alpha=infer(session,img,code,p,(i-12)//3,'ultraq' in name,seq=seq)
            if not i%6:
                x,y=tips[(i-12)//6]
                hits.append(int(alpha[2*y,2*x]>=128))
                leaks.append(int(alpha[2*bg[1],2*bg[0]]>=128))
        print(name,clip,hits,leaks,flush=True)
        stream.release()
    session.close()
if __name__=='__main__':
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    for spec in sys.argv[1:]:
        name,code=spec.split(':')
        motion(name,int(code))
