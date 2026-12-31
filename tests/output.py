import tempfile
import subprocess
from app.runtime import binary, HIDDEN
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import cv2
import av
from app.project import Project, put
from app.export import export, formats, IMAGES, MOVIES
from app.video import Clip
from app.tracking import Control, Cancelled
from app.refinement import refine
from tests.media import generate


class OutputTest(unittest.TestCase):
    def test_audio_range(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.project.HOME",Path(tmp)):
            source = generate(Path(tmp)/"base.mp4")
            mux = Path(tmp)/"audio.mov"
            subprocess.run([binary("ffmpeg"),"-v","error","-i",source.path,"-f","lavfi",
                            "-i","anullsrc=r=48000:cl=stereo","-t","0.5","-c:v","copy",
                            "-c:a","pcm_s16le",str(mux)],check=True,creationflags=HIDDEN)
            p = Project(type(source).open(mux),start=3,end=8)
            token = put(p.cache,np.full((270,480),255,np.uint8))
            p.current.masks = {str(i):token for i in range(3,9)}
            p.export = dict(directory=tmp,name="clip",format="ProRes 4444 MOV",audio=True)
            folder = export(p, Control(), lambda *_:None)
            with av.open(str(folder/"clip.mov")) as result:
                track = result.streams.audio[0]
                self.assertAlmostEqual(float(track.duration*track.time_base),.25,places=3)

    def test_refine(self):
        mask = np.zeros((64,64),np.uint8)
        mask[16:48,16:48] = 255
        mask[28,28] = 0
        mask[0,0] = 255
        fixed = refine(mask,{"Fill holes":3,"Remove specks":2})
        self.assertEqual(fixed.sum(),32*32*255)
        self.assertTrue(refine(mask,{"Grow / shrink":1}).sum() > mask.sum())
        self.assertTrue(refine(mask,{"Grow / shrink":-1}).sum() < mask.sum())
        self.assertTrue(0 < refine(mask,{"Feather":3})[16,20] < 255)
        self.assertEqual(refine(mask,{},[[0,2,[[21,21]]]])[21,21],0)
        self.assertEqual(mask[21,21],255)
        guide = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        edges = refine(mask,{"Edge guide":3},rgb=guide)
        self.assertGreater(edges[16,20],250)
        self.assertLess(edges[15,20],5)

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.project.HOME",Path(tmp)):
            clip = generate(Path(tmp)/"test.mp4", 5)
            p = Project(clip,start=1,end=3)
            mask = np.zeros((270,480),np.uint8)
            mask[:,100:200] = 255
            for i in range(1,4):
                p.current.masks[str(i)] = put(p.cache, mask)
            still = Path(tmp)/"frame.png"
            cv2.imencode(".png",np.dstack([mask,mask,mask,np.full_like(mask,255)]))[1].tofile(still)
            self.assertEqual(formats(clip), MOVIES)
            for k, kind in enumerate(MOVIES):
                p.export = dict(directory=tmp,name=f"out{k}",format=kind,color=[21,23,22],
                                background=clip.path if kind=="Video MOV" else str(still))
                folder = export(p,Control(),lambda n,t:None)
                if "MOV" in kind:
                    with av.open(str(folder/f"out{k}.mov")) as video:
                        rgba = next(video.decode(video=0)).to_ndarray(format="rgba")
                        if k<2:
                            channel = 0 if kind=="Matte ProRes MOV" else 3
                            self.assertGreater(rgba[10,150,channel],250)
                            self.assertLess(rgba[10,10,channel],5)
                self.assertEqual([x.suffix for x in folder.iterdir()],[".mov"])
            p.export.update(format="Transparent PNG",name="wrong")
            with self.assertRaises(ValueError):
                export(p,Control(),lambda *_:None)
            photo = Project(Clip.open(still))
            self.assertEqual(formats(photo.clip),IMAGES)
            photo.current.masks["0"] = put(photo.cache, mask)
            for k,kind in enumerate(IMAGES):
                photo.export = dict(directory=tmp,name=f"image{k}",format=kind,
                                    color=[10,20,30],background=str(still))
                folder = export(photo,Control(),lambda *_:None)
                self.assertEqual([x.suffix for x in folder.iterdir()],[".png"])
                image = cv2.imdecode(np.fromfile(folder/f"image{k}.png",np.uint8),-1)
                if k<2:
                    np.testing.assert_array_equal(image if k==1 else image[:,:,3],mask)
            photo.export.update(format=MOVIES[0],name="wrong2")
            with self.assertRaises(ValueError):
                export(photo,Control(),lambda *_:None)
            control = Control()
            p.export.update(name="cancelled",format=MOVIES[0])
            with self.assertRaises(Cancelled):
                export(p,control,lambda n,t:control.stop.set())
            self.assertFalse((Path(tmp)/"cancelled").exists())
