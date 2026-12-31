"""A moving subject disappears across the former 48-frame restart."""
import unittest
import cv2
import numpy as np
import torch
from app.ofx_worker import Tracker
from app.refinement import refine
from app.segmentation import trim_memory
from types import SimpleNamespace


def shot(index):
    frame = np.full((270,480,3),(25,33,64),np.uint8)
    cv2.circle(frame,(365,132),41,(65,185,155),-1)
    if not 45<=index<=49:
        cv2.circle(frame,(90+index*2,132),43,(237,136,35),-1)
    return frame


def run_shot():
    torch.set_num_threads(4)
    tracker = Tracker()
    key = (480,270,512,((90/480,132/270,1),(365/480,132/270,0)))
    requests = []
    def fetch(index):
        requests.append(index)
        return shot(index)
    masks = {i:tracker.predict(key,i,fetch) for i in [0,43,47,52,60,43]}
    tracker.reset()
    return masks, requests


class ContinuityTest(unittest.TestCase):
    def test_live_requests_and_motion(self):
        torch.set_num_threads(4)
        tracker = Tracker()
        key = (480,270,512,((90/480,132/270,1),(365/480,132/270,0)))
        try:
            for frame in (0,1,2,3,43,44,45,46,47,48,49,50,51,52,60,43,-1,-2,1):
                requested = []
                def fetch(index):
                    requested.append(index)
                    return shot(index)
                scores = tracker.live(key,frame,fetch)
                self.assertTrue(set(requested)<={0,frame})
                self.assertLessEqual(len(requested),2)
                if frame in (45,46,47,48,49):
                    self.assertLess((scores>127).sum(),100)
                else:
                    self.assertGreater(scores[132,90+frame*2],127)
                    self.assertLess(scores[132,365],128)
        finally:
            tracker.reset()

    def test_interior_gaps(self):
        scores = np.zeros((394,686),np.uint8)
        cv2.ellipse(scores,(345,180),(145,170),0,0,360,255,-1)
        for x in (303,408):
            cv2.circle(scores,(x,90),19,0,-1)
        scores[222:250,355:385] = 0
        opts = {"Model size":768,"Cleanup":1}
        alpha = refine(scores,opts,points=[(350,165,1),(408,90,0)])
        self.assertEqual(alpha[90,303],255)
        self.assertEqual(alpha[90,408],0)
        self.assertEqual(alpha[235,370],255)
        self.assertEqual(alpha[90,70],0)

    def test_memory_is_bounded(self):
        model = SimpleNamespace(max_obj_ptrs_in_encoder=16,num_maskmem=7,
                                memory_temporal_stride_for_eval=1)
        recent,tracked = {},{0:True}
        obj = {"cond_frame_outputs":{0:True},"non_cond_frame_outputs":recent}
        state = {"output_dict_per_obj":{0:obj},"frames_tracked_per_obj":{0:tracked}}
        for frame in range(1,20001):
            recent[frame] = tracked[frame] = True
            trim_memory(state,frame,model)
        self.assertEqual(sorted(recent),list(range(19985,20001)))
        self.assertEqual(len(tracked),17)
        self.assertIn(0,obj["cond_frame_outputs"])

    def test_stripes_and_clicks(self):
        scores = np.zeros((218,342),np.uint8)
        scores[20:200,20:242] = 255
        for x in range(158,225,15):
            scores[102:185,x:x+5] = 0
            for y in range(107,180,8):
                cv2.circle(scores,(x+2,y),4,0,-1)
        scores[88,105] = 0
        scores[50:150,50:80] = 0
        scores[86:89,115:118] = 0
        for strength in (1,2):
            opts = {"Model size":768,"Cleanup":strength}
            alpha = refine(scores,opts,points=[(116,87,0)])
            self.assertGreater((alpha[112:173,155:225]>127).mean(),.97)
            self.assertLess(alpha[87,116],128)
            self.assertEqual(alpha[88,105],255)
            self.assertEqual(alpha[103,65],0)
            self.assertFalse(alpha[:,255:].any())
            self.assertTrue(((alpha>0)&(alpha<255)).any())
            self.assertTrue(np.array_equal(refine(scores,dict(opts,Invert=True),
                                                  points=[(116,87,0)]),255-alpha))
        self.assertTrue(np.array_equal(scores,refine(scores,{"Cleanup":0})))

    def test_reappearance(self):
        masks, requests = run_shot()
        self.assertEqual(requests,list(range(61)))
        for i in (0,43,52,60):
            self.assertGreater(masks[i][132,90+2*i],127)
            self.assertLess(masks[i][132,365],128)
        self.assertLess((masks[47]>127).sum(),100)
