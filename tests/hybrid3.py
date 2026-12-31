"""Worker-level invariants for the native 3.0 protocol."""
import unittest
from io import BytesIO
from unittest.mock import patch
import cv2, torch
import numpy as np
from app.ofx_worker import DEFAULTS, Sessions, HEADER, INDEX, process_requests,settings
from app.hybrid import Memory, preserve_edges, decode, region, refine_region


class HybridTests(unittest.TestCase):
    def test_enclosed_chest_gap(self):
        from tests.openings312 import scene
        from app.refinement import refine
        from app.gaps import enclosed, protect_openings
        from app.mask_quality import cleanup
        for i in range(4):
            rgb,scores,gap=scene(i)
            scores[120:124,110:114]=0
            self.assertGreater(cv2.countNonZero(gap),100)
            for strength in (1,2):
                fx={"Model size":384,"Cleanup":strength,"Preserve openings":True}
                a=refine(scores,fx)
                self.assertLess(a[121,111],128)
                self.assertLess(a[123,178],128)
                self.assertGreater(a[100,121],240)
                filled=cleanup(a.copy(),(),0,40,0,0)
                self.assertGreater(filled[121,111],128)
                self.assertLess(filled[123,178],128)
            self.assertFalse(enclosed(scores)[0,0])
            self.assertFalse(protect_openings(scores,np.full_like(scores,255))[123,178])

    def test_small_fingers_and_occlusion(self):
        from app.hybrid import PartRecovery
        from tests.fingers311 import scene
        for hidden in (False,True):
            tracker = PartRecovery()
            rgb,alpha = scene(0)
            calls = []
            def decline(patch,prompt):
                calls.append(prompt)
                return np.zeros(patch.shape[:2],np.uint8)
            tracker.update(0,rgb,alpha,decline)
            rgb,alpha = scene(1,hidden)
            alpha[:44] = 0
            self.assertIs(tracker.update(1,rgb,alpha,decline),alpha)
            self.assertEqual(len(calls),0 if hidden else 1)
            if calls:
                self.assertGreaterEqual(len(calls[0]['points']),4)

    def test_missing_projection_needs_current_sam(self):
        from app.hybrid import PartRecovery
        from tests.limbs310 import scene
        for kind, direction in ((0,1), (1,-1), (2,1)):
            t = PartRecovery()
            old, prior, _ = scene(0,kind)
            img, truth, region = scene(1,kind)
            damaged = truth.copy()
            damaged[region] = 0
            calls = []
            def reject(patch, prompt):
                calls.append(prompt)
                return np.zeros(patch.shape[:2],np.uint8)
            t.update(0,old,prior,reject)
            out = t.update(direction,img,damaged,reject)
            self.assertEqual(len(calls),1)
            self.assertIs(out,damaged)
            self.assertLessEqual(max(t.previous[2].shape),448)
            # A disconnected or over-broad proposal must not fill the gap.
            t.update(0,old,prior,reject)
            out = t.update(direction,img,damaged,lambda a,p: np.full(a.shape[:2],255,np.uint8))
            self.assertIs(out,damaged)

    def test_skip_part_recovery_on_cover_seek_cut_or_disable(self):
        from app.hybrid import PartRecovery
        from app.ofx_worker import Tracker
        from tests.limbs310 import scene
        old,prior,_ = scene(0,0)
        covered,remaining,_ = scene(1,0,True)
        img,_,_ = scene(1,0)
        def unexpected(*_):
            self.fail('Unexpected recovery query')
        for index,frame in ((1,covered),(3,img),(1,255-old),(0,img)):
            t = PartRecovery()
            t.update(0,old,prior,unexpected)
            self.assertIs(t.update(index,frame,remaining,unexpected),remaining)
        node = Tracker()
        node.key = (432,288,21248,())
        node.parts.update(0,old,prior,unexpected)
        node.query = unexpected
        node.tracked(1,img,remaining,0,0,False)
        node.reset()
        self.assertIsNone(node.parts.previous)

    def test_contour_overfill_and_protected_click(self):
        from app.contours import trace_outline
        mask=np.zeros((140,190),np.uint8)
        mask[25:115,32:145]=255
        rgb=np.full((140,190,3),35,np.uint8)
        rgb[25:115,35:145]=180
        before=mask.copy()
        out=trace_outline(mask,rgb,5,65,[(33,80,1)])
        self.assertFalse(out[60,33])
        self.assertEqual(out[80,33],255)
        self.assertEqual(out[60,35],255)
        self.assertTrue(np.all(out<=mask))
        self.assertTrue(np.array_equal(before,mask))
        self.assertTrue(np.array_equal(mask,trace_outline(mask,rgb,5,0,())))

    def test_learned_contours(self):
        from app.contours import trace_outline
        from tests.train_contours import sample
        rng=np.random.default_rng(52471)
        for kind in range(3):
            saved=lost=0
            for i in range(40):
                rgb,truth,a=sample(rng,kind+3*i)
                b=trace_outline(a,rgb,3,65,())
                self.assertTrue(np.all(b<=a))
                saved+=np.count_nonzero((a>b)&(truth==0))
                lost+=np.count_nonzero((a>b)&(truth!=0))
            self.assertGreater(saved,2*lost,(kind,saved,lost))

    def test_stationary_drawer_and_new_limbs(self):
        from app.hybrid import stationary_spill
        previous=np.zeros((180,220),np.uint8)
        previous[20:164,100:190]=255
        mask=previous.copy()
        mask[55:131,62:100]=255
        gray=np.full_like(mask,60)
        gray[previous>0]=175
        gray[55:131:6,62:100]=15
        cut=stationary_spill(mask,previous,gray,gray,previous)
        self.assertIsNotNone(cut)
        self.assertTrue(cut[80,75])
        self.assertFalse(cut[previous>0].any())
        moving=gray.copy()
        moving[55:131,62:100]=161
        self.assertIsNone(stationary_spill(mask,previous,moving,gray,previous))

    def test_clothing_prefers_nested_shape(self):
        from app.mask_quality import choose_candidate
        # Three SAM proposals include a whole subject, shirt and a tiny logo.
        proposals=torch.full((1,3,128,128),-5.)
        proposals[0,0,12:120,26:102]=5.
        proposals[0,1,42:85,30:98]=5.
        proposals[0,2,58:65,60:67]=5.
        img=np.zeros((128,128,3),np.uint8)
        for mask,shade in zip(proposals[0],(100,190,250)):img[mask.numpy()>0]=shade
        out=(proposals,torch.tensor([[.93,.90,.81]]),None,None)
        for whole,part,idx in [(True,False,0),(False,True,1)]:
            hook=choose_candidate(img,[(62,61,1)],whole,part)
            self.assertEqual(int(hook(None,None,out)[1].argmax()),idx)
        # Extra clicks explicitly asking for more area override part preference.
        hook=choose_candidate(img,[(62,61,1),(62,29,1)],False,True)
        self.assertEqual(int(hook(None,None,out)[1].argmax()),0)

    def test_gap_recovery(self):
        from app.gaps import recover_gaps
        mask=np.zeros((130,160),np.uint8)
        mask[14:116,30:130]=255
        rgb=np.full((130,160,3),180,np.uint8)
        rgb[14:90,60:66]=40
        mask[14:64,60:66]=0
        for level in (mask,mask.T.copy()):
            transposed=level.shape!=mask.shape
            img=rgb.transpose(1,0,2) if transposed else rgb
            result=recover_gaps(level,img,level,128,3,65,())
            if transposed:result=result.T
            self.assertTrue(np.all(result<=mask))
            self.assertFalse(result[70,62])
            self.assertTrue(result[70,59] and result[70,66])
        protected=recover_gaps(mask,rgb,mask,128,3,65,[(62,72,1)])
        self.assertTrue(protected[75,62])
        self.assertTrue(np.array_equal(mask,recover_gaps(mask,rgb,mask,128,3,0,())))
        filled=mask.copy()
        filled[14:90,60:66]=255
        self.assertTrue(recover_gaps(filled,rgb,filled,128,3,65,())[64,62])
        self.assertFalse(recover_gaps(filled,rgb,filled,128,3,65,[(62,64,0)])[76,62])

    def test_preserve_deliberate_hole_fill(self):
        from app.gaps import recover_gaps
        mask=np.full((80,120),255,np.uint8)
        scores=mask.copy()
        scores[30:50,60:63]=0
        img=np.full((80,120,3),40,np.uint8)
        self.assertFalse(recover_gaps(mask,img,scores,128,3,65,())[45,61])
        self.assertTrue(recover_gaps(mask,img,scores,128,3,65,(),80)[45,61])

    def test_distant_hand_and_stripes(self):
        from tests.gaps36 import scene
        from app.gaps import recover_gaps
        img,a,f,g=scene(2,0)
        spill=a.copy()
        spill[131:196,137:209]=255
        spill[60:78,146:177]=255
        out=recover_gaps(spill,img,spill,128,2,65,())
        for area in (g,f):
            before=np.count_nonzero((a==0)&(spill>0)&area)
            after=np.count_nonzero((a==0)&(out>0)&area)
            self.assertLess(after,before*.65,(before,after))
        self.assertLess(np.count_nonzero((a>0)&(out==0)),100)

    def test_settings_and_retirement(self):
        self.assertEqual(settings(1024).model,"Small")
        self.assertEqual(settings(41984).model,"Large")
        self.assertEqual(decode(58368),("Large",1024,3))
        with self.assertRaises(ValueError):decode(7*2048+384)
        s=Sessions()
        a=s.acquire(1,41984)
        b=s.acquire(2,58368)
        self.assertIs(a.engine,b.engine)
        self.assertIsNot(a.identity,b.identity)
        self.assertIsNot(s.acquire(1,21504).engine,b.engine)
        self.assertNotIn(2,s.nodes)
        s.cap=512<<20
        with patch("torch.cuda.mem_get_info",return_value=(1024**3,8*1024**3)),patch("torch.cuda.memory_reserved",return_value=0):
            self.assertTrue(s.prefer_cpu(41984))

    def test_memory(self):
        m=Memory(2,DEFAULTS)
        a=np.zeros((128,192),np.uint8)
        a[40:93,75:116]=255
        rgb=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
        bank=dict(cond_frame_outputs={0:True},non_cond_frame_outputs={})
        for i in range(45):
            features=torch.zeros(1,4,8,12)
            features[:,1,2:6,5:7]=1
            state=dict(cached_features={i:(None,{'vision_features':features})},output_dict_per_obj={0:bank})
            if i:bank['non_cond_frame_outputs'][i]=True
            m.observe(state,i)
            pred=np.zeros_like(a) if i==18 else a
            m.evaluate(i,rgb,pred)
            if i==18:
                self.assertNotIn(i,bank['non_cond_frame_outputs'])
                self.assertGreater(m.lost,0)
        self.assertIn(0,bank['cond_frame_outputs'])
        self.assertEqual(len(bank['cond_frame_outputs']),3)
        self.assertLessEqual(len(m.prototypes),4)
        self.assertEqual(m.lost,0)
        cut=m.evaluate(45,np.full_like(rgb,240),a)
        self.assertTrue(m.cut)
        self.assertFalse(cut.any())

    def test_detail_and_holes(self):
        a=np.zeros((160,240),np.uint8)
        a[50:112,79:154]=255
        a[53:93,99:102]=0
        a[63:98,125:128]=0
        a[92:94,144:175]=255
        smooth=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
        out=preserve_edges(smooth,a,128,65)
        self.assertFalse(out[73,100])
        self.assertEqual(out[92,170],255)
        m=Memory(2,DEFAULTS)
        rgb=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
        self.assertIsNotNone(region(a,2))
        np.testing.assert_array_equal(refine_region(m,0,rgb,a,lambda patch,p:np.zeros(patch.shape[:2],np.uint8),()),a)

    def test_restore_on_seek(self):
        s=Sessions()
        points=b"+500000500000+700000600000"
        payload=points+b'|'+','.join(map(str,DEFAULTS)).encode()
        w,h=64,48
        header=HEADER.pack(w,h,1,21504,0,0,0,5,-5,len(payload),0,-150)
        prior=np.zeros((h,w),np.uint8)
        prior[10:40,20:49]=255
        wire=header+(payload+(b'D'+bytes(w*h*3))*2+b'D'+prior.tobytes())
        out=BytesIO()
        def engine(config,reader,dimensions,order,prompt,seed):
            np.testing.assert_array_equal(seed,prior)
            yield 0,prior
            yield 1,prior
        with patch.object(s.acquire(0,21504).engine,'predict',side_effect=engine):
            with self.assertRaises(EOFError):process_requests(BytesIO(wire),out,None,s)
        self.assertTrue(out.getvalue().startswith(b'G'+INDEX.pack(1)+b'G'+INDEX.pack(0)+b'AS'))
        self.assertTrue(out.getvalue().endswith(prior.tobytes()))

    def test_spill_control(self):
        from app.hybrid import local_add,reject_spill
        prior=np.zeros((216,384),np.uint8)
        prior[18:204,25:179]=255
        proposal=prior.copy()
        proposal[90:106,10:35]=255
        proposal[24:157,232:345]=255
        proposal[56:59,176:236]=255
        addition=local_add(prior,proposal,(14,98,1))
        self.assertEqual(addition[98,14],255)
        self.assertTrue((addition>=prior).all())
        self.assertFalse(addition[:,222:].any())
        self.assertFalse(local_add(prior,proposal,(90,81,1))[:,222:].any())
        self.assertEqual(local_add(prior,proposal,(264,86,1))[86,264],255)
        reject=reject_spill(proposal,prior)
        self.assertIsNotNone(reject)
        self.assertTrue(reject[86,264])
        self.assertFalse(reject[prior>0].any())
        self.assertIsNone(reject_spill(proposal,proposal))

    def test_accuracy_range(self):
        from app.hybrid import inference_stride,verification_due,verify_crop
        for size in (384,512,768,1024):
            gaps=[inference_stride(size,n,True) for n in range(1,11)]
            self.assertEqual(gaps,sorted(gaps,reverse=True))
            self.assertEqual(gaps[4],6 if size==384 else 3 if size==512 else 1)
            self.assertEqual(gaps[-1],1)
            self.assertEqual(inference_stride(size,1,False),1)
        for direction in (1,-1):
            counts=[sum(verification_due(direction*i,n) for i in range(120)) for n in range(5,11)]
            self.assertEqual(counts,[0,15,24,40,60,120])
        a=np.zeros((100,120),np.uint8)
        a[12:72,23:65]=255
        img=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
        def query(crop,prompt):
            x,y,_=prompt['points'][0]
            self.assertTrue(crop[y,x,0])
            return crop[:,:,0]
        np.testing.assert_array_equal(a,verify_crop(img,a,query,[(25,16,1)]))
        np.testing.assert_array_equal(a,verify_crop(img,a,lambda crop,p:np.zeros(crop.shape[:2],np.uint8),()))

    def test_worker_restores_shared_cuda_budget(self):
        from app.ofx_worker import serve
        from types import SimpleNamespace
        with patch("torch.cuda.is_available",return_value=True), \
             patch("torch.cuda.get_device_properties",return_value=SimpleNamespace(total_memory=8<<30)), \
             patch("torch.cuda.mem_get_info",return_value=(800<<20,8<<30)), \
             patch("torch.cuda.get_per_process_memory_fraction",return_value=.7), \
             patch("torch.cuda.set_per_process_memory_fraction") as limit:
            serve(BytesIO(),BytesIO())
            self.assertEqual(limit.call_args_list[0].args,(.0625,0))
            self.assertEqual(limit.call_args_list[-1].args,(.7,0))

    def test_wrapped_cuda_error_uses_cpu(self):
        w,h=64,48
        opts=DEFAULTS+(10,)
        data=b"+500000500000|"+','.join(map(str,opts)).encode()
        header=HEADER.pack(w,h,0,4608,0,0,0,5,-4,len(data),0,-150)
        s=Sessions()
        tracker=s.acquire(0,4608)
        def predict(*args):
            if not tracker.cpu:
                raise RuntimeError("config") from torch.cuda.OutOfMemoryError("simulated")
            return np.zeros((h,w),np.uint8)
        with patch.object(tracker,"live",side_effect=predict),patch("torch.cuda.empty_cache"):
            with self.assertRaises(EOFError):
                process_requests(BytesIO(header+data),BytesIO(),None,s)
        self.assertTrue(tracker.cpu)
        self.assertEqual(tracker.accuracy,10)
