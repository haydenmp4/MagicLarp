"""Produce a short self-contained Resolve interchange test shot."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from tests.media import generate
from app.project import Project
from app.tracking import track, Control
from app.segmentation import Engine
from app.export import export

if __name__ == "__main__":
    torch.set_num_threads(4)
    folder = Path("Demo").resolve()
    folder.mkdir(exist_ok=False)
    with TemporaryDirectory() as cache, patch("app.project.HOME",Path(cache)):
        p = Project(generate(folder/"Source.mp4",24))
        p.current.prompts["0"] = {"points":[[105,135,1],[370,135,0]]}
        def accept(index,key,*args):
            p.current.masks[str(index)] = key
        track(p,Engine(),"forward",Control(),accept,print)
        for name,kind in [("Cutout","ProRes 4444 MOV"),
                          ("MatteMovie","Matte ProRes MOV")]:
            p.export = dict(directory=str(folder),name=name,format=kind)
            export(p,Control(),lambda *_:None)
