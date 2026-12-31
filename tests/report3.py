"""Score worker alpha files against DAVIS labels and plot mask comparisons."""
from tests.compare3 import *
from PIL import ImageDraw,ImageFont
import csv

DOC=Path('docs')
def mask(n,c,i):
    m=cv2.imread(str(D/n/f'{c}-{i}.png'),0)
    if m is None:raise FileNotFoundError((n,c,i))
    return m>127

def summary(z,name):
    memory,rows=json.loads((D/name/'data.json').read_text())
    assert len(rows)==160
    avg=lambda key:np.mean([r[key] for r in rows])
    warm=[r for r in rows if r['i']]
    switches=lost=other=0
    for c in SEQUENCES:
        previous=None
        for i in range(20):
            lab=np.asarray(Image.open(io.BytesIO(z.read(f'DAVIS/Annotations/480p/{c}/{i:05}.png'))))
            m=mask(name,c,i)&(lab!=255)
            count=np.bincount(lab.ravel(),minlength=256)[1:255]
            hit=np.bincount(lab[m],minlength=256)[1:255]
            iou=hit/np.maximum(count+m.sum()-hit,1)
            if iou.max()<.15:
                lost+=1
                continue
            now=int(iou.argmax())
            other+=int(now!=0)
            if previous is not None:switches+=int(previous!=now)
            previous=now
    values=[avg('iou'),avg('boundary'),avg('fp'),avg('drift'),
            np.mean([r['jitter'] for r in warm]),avg('fine')/avg('total'),switches,other,lost,
            1/np.mean([r['sec'] for r in warm]),*memory]
    return [name]+[round(float(v),5) for v in values]

def chart(z):
    cases=[('parkour',16,'Running'),('motocross-jump',14,'Motorcycle jump'),
           ('judo',14,'Overlapping subjects'),('bmx-trees',17,'Rider and bicycle')]
    sheet=Image.new('RGB',(1220,205+236*len(cases)),(16,21,29))
    draw=ImageDraw.Draw(sheet)
    def style(n,bold=False):
        return ImageFont.truetype('segoeuib.ttf' if bold else 'segoeui.ttf',n)
    def label(x,y,text,size=20,bold=False,color='#eaf2fa'):
        draw.text((x,y),text,font=style(size,bold),fill=color)
    label(36,20,'Magic Larp   /   One click, 20 frames',34,True)
    label(38,75,'DAVIS 2017   •   Object 1   •   Ultra Quality   •   Scores show mask IoU on each pictured frame',21,color='#a0b1c5')
    for x,t in [(38,'Sequence'),(319,'Reference'),(626,'2.4'),(930,'3.0')]:label(x,122,t,21,True)
    for j,(c,i,title) in enumerate(cases):
        y=165+j*236
        _,lab=frame(z,c,i)
        g=lab==1
        a=mask('oldultraq',c,i)
        b=mask('releaseultraq',c,i)
        x,t,w,h=cv2.boundingRect((a|b|g).astype('uint8'))
        margin=16
        roi=np.s_[max(0,t-margin):t+h+margin,max(0,x-margin):x+w+margin]
        draw.line([(36,y-5),(1184,y-5)],fill='#344050')
        label(38,y+68,title,21,True)
        label(38,y+106,f'{c}   /   f{i:02}',17,color='#a0b1c5')
        for k,m in enumerate([g,a,b]):
            # Pixel-class chart. No source photographs included.
            view=np.full((*g[roi].shape,3),[24,34,48],np.uint8)
            view[(m&g)[roi]]=[91,199,243]
            view[(~m&g)[roi]]=[255,172,84]
            view[(m&~g)[roi]]=[255,88,130]
            im=Image.fromarray(view)
            scale=min(278/im.width,174/im.height)
            im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.NEAREST)
            left=308+k*303
            sheet.paste(im,(left+(278-im.width)//2,y+9+(174-im.height)//2))
            if k:
                q=metrics(m,lab)['iou']
                label(left+103,y+188,f'{100*q:.1f}%',20,True)
    for x,text,color in [(38,'Correct foreground','#5bc7f3'),(421,'Missed subject','#ffac54'),(803,'Extra selection','#ff5882')]:
        label(x,sheet.height-46,'■  '+text,19,True,color)
    sheet.save(DOC/'Magic-Larp-3-comparison.png')

if __name__=='__main__':
    assert valid(D/'DAVIS.zip','e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492')
    with zipfile.ZipFile(D/'DAVIS.zip') as z:
        chart(z)
        names=['old','oldultraq','trialt','trials','trialb','triall','hi','midlarge','cutie',
               'xmem','cutielarge','xmemlarge','biref','vit','dino','matanyone','finaltiny','finalfast','finalultraq',
               'releasebalanced','releasehigh','releaseultraq','releaseextreme']
        with (DOC/'v3-results.csv').open('w',newline='') as dest:
            wr=csv.writer(dest)
            wr.writerow(['run','iou','boundary_f','false_positive_share','drift_px','iou_change',
                         'thin_recall','id_switches','wrong_id_frames','low_overlap_frames',
                         'warm_fps','process_peak_mib','torch_peak_mib'])
            for name in names:
                if (D/name/'data.json').is_file():wr.writerow(summary(z,name))
        with (DOC/'v3-frames.csv').open('w',newline='') as dest:
            wr=csv.writer(dest)
            wr.writerow(['run','clip','frame','iou','boundary_f','fp','centroid_error_px','iou_change','thin_hits','thin_total','sec'])
            for name in ['old','oldultraq','releasebalanced','releasehigh','releaseultraq','releaseextreme']:
                if not (D/name/'data.json').is_file():continue
                for r in json.loads((D/name/'data.json').read_text())[1]:
                    wr.writerow([name]+[r[k] for k in ['clip','i','iou','boundary','fp','drift','jitter','fine','total','sec']])
