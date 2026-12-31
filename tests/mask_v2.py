import unittest
import cv2
import numpy as np
from app.mask_quality import Identity,refine_band,cleanup,local_tolerance
from app.ofx_worker import Tracker,DEFAULTS
from tests.continuity import shot

class TestMasks(unittest.TestCase):
    def test_shape_and_subtraction(self):
        from app.mask_quality import prompt_components,subtract_click,trace_channels
        a=np.zeros((150,220),np.uint8)
        a[20:120,40:58]=255
        a[20:120,78:96]=255
        a[96:140,40:96]=255
        a[24:70,155:180]=255
        rgb=np.repeat(a[:,:,None],3,axis=2)
        rgb[:,:,:]=np.where(rgb>0,160,40)
        points=[(48,81,1)]
        b=prompt_components(a,points)
        self.assertFalse(b[30,162])
        self.assertEqual(b[30,82],255)
        b[46:53,58:78]=255
        fixed=trace_channels(b.copy(),rgb,4,65,points)
        self.assertFalse(fixed[50,67])
        self.assertEqual(fixed[50,48],255)
        for pred in [b.copy(),np.full_like(b,255),np.zeros_like(b)]:
            c=subtract_click(b,pred,points+[(67,50,0)],rgb)
            self.assertTrue(np.all(c<=b))
            self.assertFalse(c[50,67])
            self.assertEqual(c[81,48],255)

    def test_remove_dot_fringes_islands_and_protected_points(self):
        from app.mask_quality import subtract_click
        a=np.zeros((180,300),np.uint8)
        a[20:150,20:160]=255
        a[40:130,190:250]=255
        a[40:130,250:253]=85
        points=[(60,70,1),(215,80,0)]
        for pred in (a.copy(),np.full_like(a,255),np.full_like(a,110)):
            cut=subtract_click(a,pred,points,None)
            self.assertTrue(np.all(cut<=a))
            self.assertFalse(cut[40:130,190:250].any())
            np.testing.assert_array_equal(cut[:,:160],a[:,:160])
        pred=a.copy()
        pred[40:130,190:250]=115
        pred[40:130,250:253]=20
        cut=subtract_click(a,pred,points,None)
        self.assertFalse(cut[:,190:].any())
        cut=subtract_click(a,a,[(60,70,1),(61,70,0)],None)
        self.assertEqual(cut[70,60],255)
        self.assertFalse(cut[70,61])
        cut=subtract_click(a,a,[(60,70,1),(251,70,0)],None)
        self.assertFalse(cut[70,251])
        np.testing.assert_array_equal(a,subtract_click(a,np.zeros_like(a),[(60,70,1),(170,70,0)],None))

    def test_remove_dot_traces_closed_edge(self):
        from app.mask_quality import subtract_click
        a=np.full((400,500),255,np.uint8)
        rgb=np.zeros((400,500,3),np.uint8)
        rgb[175:225,225:275]=190
        cut=subtract_click(a,a,[(60,70,1),(250,200,0)],rgb)
        self.assertFalse(cut[180:220,230:270].any())
        self.assertEqual(cut[200,280],255)

    def test_open_channels_keep_real_fingers(self):
        from app.mask_quality import separate_details
        for offset in range(6):
            rgb=np.full((270,480,3),[32,61,83],np.uint8)
            a=np.zeros((270,480),np.uint8)
            a[48:220,120:310]=255
            rgb[a!=0]=[199,150,98]
            for x in range(142,185,9):
                rgb[48:82,x+offset:x+offset+3]=[32,61,83]
            rgb[162:220,244:248+offset]=[32,61,83]
            rgb[110:115,204:208]=[32,61,83]
            out=separate_details(a,rgb,a,512,65)
            self.assertLess(out[72,143+offset],128)
            self.assertGreater(out[72,147+offset],127)
            self.assertLess(out[180,245],128)
            self.assertGreater(out[112,205],127)
        self.assertTrue(np.array_equal(a,separate_details(a,rgb,a,512,0)))

    def test_moving_fingers_legs_and_wire(self):
        from app.mask_quality import separate_details
        from app.refinement import refine
        counts=np.zeros((3,2),int)
        for kind in range(3):
            t=Tracker()
            def source(i):
                x=230+i*2
                a=np.zeros((270,480),np.uint8)
                a[99:165,x-27:x+28]=255
                if kind==0:
                    for d in range(-2,3):a[73+abs(d)*3:103,x+10*d-3:x+10*d+4]=255
                if kind==1:
                    for sign in (-1,1):
                        cv2.line(a,(x+sign*8,160),(x+sign*(12+i),226),255,13)
                if kind==2:a[125:128,x+23:x+51]=255
                rgb=np.full((270,480,3),[36,66,92],np.uint8)
                rgb[a!=0]=[201,154,118]
                return rgb,a
            try:
                for i in range(8):
                    rgb,truth=source(i)
                    s=t.live((480,270,512,((230/480,130/270,1),)),i,lambda j:source(j)[0])
                    a=refine(s,{"Model size":512,"Cleanup":1})
                    from app.mask_quality import snap_corners
                    a=snap_corners(a,rgb,512)
                    b=separate_details(a,rgb,s,512,65)
                    for j,m in enumerate((a,b)):
                        counts[kind,j]+=np.count_nonzero((m>127)!=(truth>127))
            finally:t.reset();t.engine.release()
        print("Hand, legs, wire errors",counts)
        self.assertTrue((counts[:,1]<=counts[:,0]).all())
        self.assertTrue((counts[:,1]<counts[:,0]*.5).all())
        self.assertLess(counts.sum(axis=0)[1],counts.sum(axis=0)[0])

    def test_corner_snap(self):
        from app.mask_quality import snap_corners
        image=np.full((360,640,3),245,np.uint8)
        truth=np.zeros((360,640),np.uint8)
        cv2.fillPoly(truth,[np.array([[320,15],[350,130],[545,235],[545,252],[350,243],
                                      [345,324],[295,324],[290,243],[95,252],[95,235],[290,130]])],255)
        image[truth>0]=[60,73,90]
        block=cv2.resize(cv2.resize(truth,(128,72),interpolation=cv2.INTER_AREA),(640,360),interpolation=cv2.INTER_NEAREST)
        fixed=snap_corners(block,image,512)
        before,after=[int(cv2.absdiff(m,truth).sum()) for m in (block,fixed)]
        print("Angular silhouette absolute error",before,after)
        self.assertLess(after,before*.5)

    def test_tolerance_uses_color_and_signed_points(self):
        rgb=np.full((300,520,3),[200,70,40],np.uint8)
        rgb[:,260:]=[40,90,200]
        a=np.zeros((300,520),np.uint8)
        a[:,:260]=255
        a[:,259:261]=128
        b=local_tolerance(a,rgb,[(259,170,1),(260,40,0)],90,50,50)
        self.assertGreater(b[80,259],b[80,260])
        self.assertGreater(b[170,259],b[80,259])
        self.assertLess(b[40,260],b[80,260])
        self.assertTrue(np.array_equal(b[255],b[256]))
        self.assertEqual((b[4,10],b[4,500]),(255,0))

    def test_restarts_are_bounded_through_long_occlusion(self):
        t=Tracker()
        t.options=DEFAULTS[:3]+(0,)+DEFAULTS[4:]
        key=(96,96,512,((.5,.5,1),))
        frame=np.full((96,96,3),120,np.uint8)
        starts=[]
        def predict(*args):
            starts.append(True)
            yield 0,np.full((96,96),255,np.uint8)
            while True:yield 1,np.zeros((96,96),np.uint8)
        t.engine.predict=predict
        for i in range(25):
            alpha=t.live(key,i,lambda _:frame)
            self.assertEqual(bool(alpha.any()),i==0)
        self.assertEqual(len(starts),4)
        self.assertEqual(t.missing,24)
        t.reset()

    def test_partial_disappearance_keeps_fragment_and_warns(self):
        identity=Identity()
        frame=np.full((96,96,3),110,np.uint8)
        mask=np.full((96,96),255,np.uint8)
        identity.evaluate(0,frame,mask)
        mask[:88]=0
        self.assertTrue(identity.evaluate(1,frame,mask).any())
        self.assertLess(identity.confidence,70)

    def test_reject_intruder_and_cut(self):
        identity=Identity()
        image=shot(0)
        orange=(image[:,:,0]>200).astype('uint8')*255
        green=(image[:,:,1]>175).astype('uint8')*255
        self.assertTrue(identity.evaluate(0,image,orange).any())
        self.assertFalse(identity.evaluate(1,image,green).any())
        self.assertLess(identity.confidence,50)
        self.assertTrue(identity.evaluate(2,image,orange).any())
        self.assertFalse(identity.evaluate(3,255-image,orange).any())
        self.assertTrue(identity.cut)
        self.assertTrue(identity.evaluate(0,image,orange).any())
        self.assertFalse(identity.cut)

    def test_protected_detail(self):
        a=np.zeros((180,320),np.uint8)
        a[20:150,60:240]=255
        a[50:53,80:83]=0
        a[60:63,90:93]=0
        a[90,300]=a[94,300]=255
        b=cleanup(a.copy(),[(300,90,1),(81,51,0)],8,12,10,10)
        self.assertEqual([b[50,81],b[61,91],b[90,300],b[94,300]],[0,255,255,0])

    def test_guide_and_soft_alpha(self):
        a=np.zeros((281,521),np.uint8)
        a[:,150:380]=255
        rgb=np.repeat(cv2.GaussianBlur(a,(9,9),3)[:,:,None],3,axis=2)
        b=refine_band(a,rgb,rgb[:,:,0],6,85,5,True,50,50,35)
        self.assertEqual(b[55,0],0)
        self.assertEqual(b[100,250],255)
        self.assertTrue(((b>0)&(b<255)).any())
        self.assertTrue(np.array_equal(b[255],b[256]))

    def test_dark_and_degraded(self):
        t=Tracker()
        key=(480,270,512,((90/480,132/270,1),(365/480,132/270,0)))
        rng=np.random.default_rng(900)
        frames=[]
        for i in range(18):
            frame=shot(i)
            frame=np.clip(.43*frame+10+rng.normal(0,4,frame.shape),0,255).astype('uint8')
            frame=cv2.imdecode(cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,35])[1],1)
            frames.append(frame)
        try:
            for i in range(len(frames)):
                scores=t.live(key,i,frames.__getitem__)
                self.assertGreater(scores[132,90+i*2],127)
                self.assertLess(scores[132,365],128)
        finally:t.reset()
