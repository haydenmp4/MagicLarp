"""Sparse hand landmarks assessed on original MediaPipe assets plus controlled VOS tests."""
from tests.compare3 import *
from tests.continuity import shot

def point(img,x,y):
    h,w=img.shape[:2]
    return f'+{round((x+.5)/w*1e6):06}{round((y+.5)/h*1e6):06}'.encode()

def test(name,code):
    session=worker.Sessions()
    detail='ultraq' in name or 'extreme' in name
    dest=D/name
    dest.mkdir(exist_ok=True)
    for seq,(file,sha,click,gaps,fingers) in enumerate([
        ('right_hands','4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f',(550,232),
         [(453,222),(462,237),(494,83),(506,135),(516,159),(564,81),(563,141),(562,158),(619,98),(611,130),(606,154)],
         [(394,205),(439,249),(462,51),(477,125),(535,22),(536,110),(597,42),(587,130),(649,91),(631,151)]),
        ('woman_hands','70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12',(345,387),
         [(401,347),(418,344),(430,369),(451,361),(418,399),(424,399),(430,398),(436,397),(443,396),(450,394),(456,392)],
         [(418,330),(446,350),(468,374),(461,402),(385,438)])]):
        assert valid(D/(file+'.jpg'),sha)
        im=cv2.cvtColor(cv2.imread(str(D/(file+'.jpg'))),cv2.COLOR_BGR2RGB)
        a=infer(session,im,code,point(im,*click),0,detail,seq=seq)
        cv2.imwrite(str(dest/(file+'.png')),a)
        print(name,file,'gaps/fingers',sum(a[y,x]<128 for x,y in gaps),sum(a[y,x]>=128 for x,y in fingers),flush=True)
        if seq==0:
            pts=point(im,*click)+point(im,175,127)
            b=infer(session,im,code,pts,0,detail,a,seq=seq)
            c=infer(session,im,code,pts+b'-'+point(im,175,127)[1:],0,detail,b,seq=seq)
            assert np.all(b>=a) and np.all(c<=b) and b[127,175]>=128 and c[127,175]==0
    if os.getenv('ML_HANDS_ONLY'):return
    hidden=[];returned=[];switch=[];drift=[]
    for i in range(66):
        a=infer(session,shot(i),code,point(shot(0),90,132),i,detail,seq=2)
        switch.append(int(a[132,365]>127))
        if 45<=i<=49:hidden.append(int((a>127).sum()))
        if i>=50:returned.append(int(a[132,90+2*i]>127))
        if i not in range(45,50):
            y,x=np.where(a>127)
            drift.append(np.hypot(x.mean()-90-2*i,y.mean()-132) if x.size else 480)
    print(name,'hidden',hidden,'recovery',sum(returned),'of 16','switch frames',sum(switch),'drift',np.mean(drift),flush=True)
    game=Image.open(HOME/'compare-v2/microtd.gif')
    areas=[]
    for i in range(16):
        game.seek(120+i)
        rgb=np.asarray(game.convert('RGB'))
        m=infer(session,rgb,code,point(rgb,72,72),i,detail,seq=3)
        areas.append(int((m>127).sum()))
    print(name,'microTD selected pixel counts',areas,flush=True)
    session.close()
if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    for spec in sys.argv[1:]:
        name,code=spec.split(':')
        test(name,int(code))
