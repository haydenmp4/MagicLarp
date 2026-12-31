from threading import Event
from time import perf_counter
import cv2
import numpy as np
from app.project import Project, get, put
from app.video import Reader
from app.segmentation import Engine


class Cancelled(Exception):
    pass


class Control:
    def __init__(self):
        self.stop = Event()
        self.pause = Event()

    def check(self):
        while self.pause.is_set() and not self.stop.wait(.1):
            pass
        if self.stop.is_set():
            raise Cancelled()


def paint(mask, strokes):
    for add, radius, path in strokes:
        if len(path) > 1:
            cv2.polylines(mask, [np.int32(path)], False, 255*add, 2*radius)
        for point in (path[0], path[-1]):
            cv2.circle(mask, tuple(point), radius, 255*add, -1)
    return mask


def track(project: Project, engine: Engine, direction: str, control: Control,
          emit, status, chunk=None):
    """Keep the original anchor through occlusions. Explicit chunk limits are optional."""
    if chunk is not None and chunk < 2:
        raise ValueError("Chunks need at least two frames")
    clip, obj, start = project.clip, project.current, project.index
    ends = {"frame": [start], "back": [project.start], "forward": [project.end],
            "both": [project.end, project.start]}[direction]
    if direction != "frame" and not project.start <= start <= project.end:
        raise ValueError("Move the playhead inside the selected range.")
    total = 1 + sum(abs(end - start) for end in ends)
    t0 = perf_counter()
    done = set()
    anchors = {int(k) for k, v in obj.prompts.items() if v}
    masks = obj.masks.copy()

    def run(config):
        with Reader(clip) as reader:
            for end in ends:
                step = 1 if end >= start else -1
                first = start
                while True:
                    control.check()
                    count = abs(end-first)+1
                    if chunk is not None:
                        count = min(chunk,count)
                    order = range(first, first + count*step, step)
                    # Stop before the next independently corrected frame.
                    next_anchor = min((i for i in anchors if i in order[1:]),
                                      key=lambda i:abs(i-first),default=None)
                    if next_anchor is not None:
                        order = order[:abs(next_anchor-first)]
                    key = str(first)
                    prompt = obj.prompts.get(key, {})
                    seed = None
                    strokes = prompt.get("strokes", [])
                    if (strokes and key in masks) or not (prompt.get("points") or prompt.get("box")):
                        if key not in masks:
                            raise ValueError(f"Add a positive point on frame {first} before tracking.")
                        seed = paint(get(project.cache, masks[key]), strokes)
                    if not seed_is_valid(seed) and len(order) > 1:
                        raise ValueError(f"Subject lost at frame {first}. Add a new point there.")
                    if seed is not None and first not in done:
                        done.add(first)
                        emit(first, masks[key], len(done), total, perf_counter()-t0)
                    for i, scores in engine.predict(config, reader.read, (clip.width, clip.height),
                                                    order, prompt, seed):
                        control.check()
                        if i == first and (seed is not None or i in done):
                            continue
                        token = put(project.cache, scores)
                        masks[str(i)] = token
                        done.add(i)
                        emit(i, token, len(done), total, perf_counter()-t0)
                    if order[-1] == end:
                        break
                    first = next_anchor if next_anchor is not None else order[-1]
    engine.run(project.settings, run, status)


def seed_is_valid(seed):
    return seed is None or (seed > 127).any()
