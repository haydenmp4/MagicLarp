from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from unittest.mock import patch
from app.ofx_export import render_source, run_job
from app.points import decode_points, pixels
from app.video import Clip
from tests.media import generate
from tests.sample import sample


class NativeDelivery(unittest.TestCase):
    def test_point_data(self):
        pair = b"+200000600000-999999000000"
        points = decode_points(pair*4096)
        self.assertEqual(len(points),8192)
        self.assertEqual(pixels(points[:2],480,270),[[96,162,1],[479,0,0]])
        for bad in (b"", pair[2:], pair[13:], b"+notcoordinates", b"?000000000000"):
            with self.assertRaises(ValueError):
                decode_points(bad)

    def test_file_types(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "picture.jpg"
            # The bytes, not the suffix, determine media type.
            cv2.imencode(".png",cv2.cvtColor(sample(0),cv2.COLOR_RGB2BGR))[1].tofile(photo)
            for name, source, expected in [
                ("photo",photo,".png"),
                ("one",generate(root/"single.mp4",1).path,".mov"),
                ("motion",generate(root/"motion.mp4",7,True).path,".mov")
            ]:
                job = root/"MLP1234.tmp"
                job.write_bytes(b"+220000500000+260000510000-770000500000-690000500000")
                # Header coordinates deliberately point to the wrong subject.
                with patch("app.ofx_export.HOME",root):
                    args = [str(source),str(root/name),"0","77","50","22","50",
                            "512","0","0","0","0"]
                    if name!="one":
                        args.append("2")
                    if name=="photo":
                        args.append("75")
                    result = run_job(args+[job.name])
                self.assertFalse(job.exists())
                self.assertEqual(result.suffix,expected)
                self.assertEqual(Clip.open(result).still,expected==".png")
                self.assertFalse(result.with_suffix(".png" if expected==".mov" else ".mov").exists())
                if expected==".png":
                    rgba = cv2.imdecode(np.fromfile(result,np.uint8),-1)
                    self.assertGreater(rgba[135,105,3],250)
                    self.assertLess(rgba[135,370,3],5)
                    with self.assertRaises(FileExistsError):
                        render_source(source,root/name,0,22,50,77,50,512,0,0,0,0)
