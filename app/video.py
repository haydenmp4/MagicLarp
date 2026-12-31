"""Presentation-order indexing and exact seeking with FFmpeg via PyAV."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import av
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from app.runtime import binary, HIDDEN


def is_still(path):
    """Inspect contents, independent of suffix and the selected frame range."""
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Convert animated or multipage images to a movie first.")
            return True
    except UnidentifiedImageError:
        return False


def read_still(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGBA")).copy()


@dataclass
class Clip:
    path: str
    width: int
    height: int
    rotation: int
    rate: str
    timebase: str
    pts: list[int]
    duration: int
    color: dict
    still: bool = False

    @classmethod
    def open(cls, path, check=lambda: None, report=lambda message: None):
        path = str(Path(path).resolve(strict=True))
        if is_still(path):
            check()
            height, width = read_still(path).shape[:2]
            return cls(path,width,height,0,"1","1",[0],1,{},True)
        output = subprocess.check_output(
            [binary("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_streams",
             "-of", "json", path], creationflags=HIDDEN)
        streams = json.loads(output)["streams"]
        if not streams:
            raise ValueError("No video stream found.")
        meta = streams[0]
        rotation = next((s["rotation"] for s in meta.get("side_data_list", [])
                         if "rotation" in s), 0)
        if rotation % 90:
            raise ValueError("Unsupported rotation. Render the shot upright first.")
        pts = []
        with av.open(path) as source:
            stream = source.streams.video[0]
            stream.thread_type = "AUTO"
            width, height = stream.width, stream.height
            rate, base = stream.average_rate, stream.time_base
            for frame in source.decode(stream):
                check()
                if (frame.width, frame.height) != (width, height):
                    raise ValueError("Variable dimensions. Render a constant-size source.")
                if frame.pts is None or (pts and frame.pts <= pts[-1]):
                    raise ValueError("Missing or non-increasing timestamps. Transcode to CFR first.")
                pts.append(frame.pts)
                if len(pts) % 100 == 0:
                    report(f"Indexing   ·   {len(pts):,} frames")
            if not pts:
                raise ValueError("No decodable frames.")
            last = frame.duration or (pts[-1] - pts[-2] if len(pts) > 1 else 0)
            if not rate and last:
                rate = len(pts) / ((pts[-1] + last - pts[0]) * base)
            if not rate:
                raise ValueError("Unknown frame rate.")
            duration = pts[-1] - pts[0] + (last or round(1 / rate / base))
        if rotation % 180:
            width, height = height, width
        return cls(path, width, height, rotation, str(rate), str(base), pts, duration,
                   {k: v for k, v in meta.items() if k.startswith("color_")})

    @property
    def fps(self):
        return float(Fraction(self.rate))

    @property
    def vfr(self):
        tick = float(Fraction(self.timebase)) * self.fps
        return any(abs((p - self.pts[0]) * tick - i) > max(.05, tick)
                   for i, p in enumerate(self.pts))

    def seconds(self, index):
        return (self.pts[index] - self.pts[0]) * float(Fraction(self.timebase))


class Reader:
    """One decoder per worker. Seek to a keyframe, then match the indexed PTS."""
    def __init__(self, clip: Clip):
        self.clip = clip
        if clip.still:
            self.source = None
            self.rgba = read_still(clip.path)
            return
        self.source = av.open(clip.path)
        self.stream = self.source.streams.video[0]
        self.next = 0
        self.frames = self.source.decode(self.stream)
        self.cached = (-1, None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.source is not None:
            self.source.close()

    def read(self, index: int) -> np.ndarray:
        if self.clip.still:
            if index != 0:
                raise IndexError(index)
            return np.ascontiguousarray(self.rgba[:,:,:3])
        if self.cached[0] == index:
            return self.cached[1]
        target = self.clip.pts[index]
        if index < self.next or index > self.next + 24:
            self.source.seek(target, stream=self.stream, backward=True)
            self.frames = self.source.decode(self.stream)
        for frame in self.frames:
            if frame.pts < target:
                continue
            if frame.pts != target:
                break
            self.next = index + 1
            rgb = frame.to_ndarray(format="rgb24")
            if self.clip.rotation:
                rgb = np.ascontiguousarray(np.rot90(rgb, self.clip.rotation // 90))
            self.cached = index, rgb
            return rgb
        raise ValueError(f"Could not decode frame {index} at PTS {target}.")
