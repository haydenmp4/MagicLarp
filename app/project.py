from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import re
from uuid import uuid4
import cv2
import numpy as np
from app.runtime import HOME
from app.segmentation import Settings
from app.video import Clip


@dataclass
class Object:
    name: str
    visible: bool = True
    prompts: dict = field(default_factory=dict)
    masks: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)


@dataclass
class Project:
    clip: Clip
    settings: Settings = field(default_factory=Settings)
    objects: list = field(default_factory=lambda: [Object("Subject 1")])
    start: int = 0
    end: int = -1
    index: int = 0
    active: int = 0
    export: dict = field(default_factory=dict)
    ranges: list = field(default_factory=list)
    cache_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        if self.end == -1:
            self.end = len(self.clip.pts)-1
        if not re.fullmatch("[a-f0-9]{32}", self.cache_id):
            raise ValueError("Invalid cache ID")
        if not (0 <= self.start <= self.end < len(self.clip.pts)
                and 0 <= self.index < len(self.clip.pts) and 0 <= self.active < len(self.objects)):
            raise ValueError("Invalid timeline or object index")

    @property
    def current(self):
        return self.objects[self.active]

    @property
    def cache(self):
        return HOME / "cache" / self.cache_id

    def save(self, path: Path):
        path.parent.mkdir(exist_ok=True, parents=True)
        part = path.with_suffix(".tmp-" + uuid4().hex)
        part.write_text(json.dumps(dict(version=1, **asdict(self))), encoding="utf-8")
        part.replace(path)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("version") != 1:
            raise ValueError("Unsupported project version")
        data["clip"] = Clip(**data["clip"])
        data["settings"] = Settings(**data["settings"])
        data["objects"] = [Object(**o) for o in data["objects"]]
        return cls(**data)

    def relink(self, path, **kwargs):
        new = Clip.open(path, **kwargs)
        old = self.clip
        if new.still != old.still or (new.width, new.height, new.timebase, new.pts) != (old.width, old.height, old.timebase, old.pts):
            raise ValueError("Replacement dimensions or timestamps differ.")
        self.clip = new


def put(cache: Path, scores: np.ndarray) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    key = uuid4().hex
    ok, data = cv2.imencode(".png", scores, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise IOError("Cannot encode mask.")
    (cache / f"{key}.png").write_bytes(data.tobytes())
    return key


def get(cache: Path, key: str) -> np.ndarray:
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Invalid mask key")
    path = cache / f"{key}.png"
    if not path.is_file():
        raise FileNotFoundError("Mask cache missing. Re-select and track the shot again.")
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None:
        raise ValueError("Damaged mask cache. Re-track this frame.")
    return data
