import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
from app.video import Clip, Reader
from app.segmentation import Engine, Settings
from app.project import Project, get
from app.runtime import binary, HIDDEN
from app.tracking import Control, track
from app.export import export
from tests.media import generate


class StressTest(unittest.TestCase):
    def test_chunk_continuity(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp, patch("app.project.HOME", Path(tmp)):
            path = Path(tmp)/"loop.mp4"
            with subprocess.Popen([binary("ffmpeg"),"-v","error","-f","rawvideo","-s","480x270",
                                   "-r","24","-pix_fmt","rgb24","-i","-","-c:v","libx264",
                                   "-pix_fmt","yuv420p",str(path)],stdin=subprocess.PIPE,
                                  creationflags=HIDDEN) as process:
                for i in range(100):
                    frame = np.full((270,480,3),(28,43,65),np.uint8)
                    cv2.circle(frame,(90+i*2,135),48,(240,145,30),-1)
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                self.assertEqual(process.wait(),0)
            p = Project(Clip.open(path),settings=Settings(size=512))
            p.current.prompts["0"] = {"points":[[90,135,1]]}
            torch.set_num_threads(4)
            order = []
            def accept(i,token,n,total,elapsed):
                order.append(i)
                mask = get(p.cache,token)
                self.assertGreater(mask[135,90+2*i],127)
                self.assertLess(mask[10,10],128)
                if n == total:
                    print(f"100 frames in {elapsed:.2f}s ({n/elapsed:.2f} fps)")
            track(p,Engine(),"forward",Control(),accept,print)
            self.assertEqual(order,list(range(100)))

    def test_resolutions(self):
        torch.set_num_threads(4)
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp, patch("app.project.HOME",Path(tmp)):
            base = generate(Path(tmp)/"source.mp4",4)
            for w,h in [(1920,1080),(2560,1440),(3840,2160)]:
                path = Path(tmp)/f"sample{w}.mov"
                subprocess.run([binary("ffmpeg"),"-v","error","-i",base.path,
                                "-vf",f"scale={w}:{h}","-pix_fmt","yuv420p","-c:v","libx264",
                                "-preset","ultrafast",str(path)],check=True,creationflags=HIDDEN)
                p = Project(Clip.open(path))
                p.current.prompts["0"] = {"points":[[w*105//480,h//2,1],[w*370//480,h//2,0]]}
                def accept(i,key,*_):
                    p.current.masks[str(i)] = key
                t = time.perf_counter()
                track(p,engine,"forward",Control(),accept,print)
                print(f"{w}x{h}, 4 frames incl. decode and cache: {time.perf_counter()-t:.2f}s")
                mask = get(p.cache,p.current.masks["3"])
                self.assertEqual(mask.shape,(h,w))
                self.assertGreater(mask[h//2,w//4],127)
                p.export = dict(directory=tmp,name=f"m{w}",format="Matte ProRes MOV")
                export(p,Control(),lambda *_: None)
            if torch.cuda.is_available():
                print("Peak torch allocation (MiB)",torch.cuda.max_memory_allocated()//2**20)

    def test_long_seek(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"long.mkv"
            subprocess.run([binary("ffmpeg"),"-v","error","-f","lavfi","-i",
                            "testsrc2=size=160x90:rate=24:duration=600","-preset","ultrafast",
                            "-c:v","libx264",str(path)],check=True,creationflags=HIDDEN)
            clip = Clip.open(path)
            self.assertEqual(14400,len(clip.pts))
            with Reader(clip) as reader:
                for frame in [0,14399,7531,0]:
                    self.assertEqual(reader.read(frame).shape,(90,160,3))
