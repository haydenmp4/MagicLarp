from pathlib import Path
import tempfile
import unittest
import subprocess
from app.runtime import binary, HIDDEN
from app.video import Clip, Reader
from tests.sample import sample


def generate(path, count=12, vfr=False):
    filters = ["-vf", "setpts=PTS+floor(N/3)", "-fps_mode", "vfr"] if vfr else []
    subprocess.run([binary("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "480x270", "-r", "24", "-i", "-", *filters, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True, creationflags=HIDDEN,
                   input=b"".join(sample(i).tobytes() for i in range(count)))
    return Clip.open(path)


class VideoTest(unittest.TestCase):
    def test_seek(self):
        with tempfile.TemporaryDirectory() as folder:
            for vfr in (False, True):
                clip = generate(Path(folder) / f"test {vfr}.mp4", 30, vfr)
                self.assertEqual(len(clip.pts), 30)
                self.assertEqual(clip.vfr, vfr)
                with Reader(clip) as reader:
                    for index in (0, 29, 17, 16, 3, 4, 10):
                        rgb = reader.read(index)
                        self.assertEqual(rgb.shape, (270, 480, 3))
                        self.assertLess(abs((rgb[135,:,0] > 195).nonzero()[0].mean() - 105 - index*5), 2)

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            Clip.open("missing-file.avi")

    def test_avi_and_webm(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = generate(Path(tmp)/"short.mp4")
            for suffix,codec in (("avi","mpeg4"),("webm","libvpx-vp9")):
                path = Path(tmp)/f"converted.{suffix}"
                subprocess.run([binary("ffmpeg"),"-v","error","-i",src.path,"-c:v",codec,str(path)],
                               creationflags=HIDDEN,check=True)
                clip = Clip.open(path)
                self.assertEqual(len(clip.pts),12)
                with Reader(clip) as reader:
                    for i in (11,1,7):
                        self.assertGreater(reader.read(i)[135,105+5*i,0],190)


