import cv2
import numpy as np


def sample(i):
    rgb = np.full((270, 480, 3), (28, 43, 65), np.uint8)
    cv2.circle(rgb, (105 + i * 5, 135), 58, (240, 145, 30), -1)
    cv2.circle(rgb, (370, 135), 55, (70, 205, 160), -1)
    return rgb


if __name__ == "__main__":
    import time
    from app.segmentation import Engine, Settings, torch
    engine = Engine()
    torch.set_num_threads(4)
    for size in (768, 512, 1024):
        start = time.perf_counter()
        for i, m in engine.predict(Settings(size=size), sample, (480, 270), range(3),
                                   {"points": [[105, 135, 1], [370, 135, 0]]}):
            print(engine.device, size, i, m[135, 105], m[135, 370], (m > 127).sum(),
                  round(time.perf_counter() - start, 2), flush=True)
            assert m[135, 105] > 127 and m[135, 370] < 128 and 8000 < (m > 127).sum() < 13000
