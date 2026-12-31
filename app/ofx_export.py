"""File export requested by the Magic Larp Inspector. No standalone editor."""
import ctypes
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
import app.project as projects
from app.runtime import HOME
from app.refinement import tolerance_threshold
from app.segmentation import Engine, Settings
from app.tracking import Control, track
from app.export import export
from app.video import Clip
from app.points import decode_points, pixels


def render_source(source, base, reference, x, y, nx, ny, size, grow, feather, invert, matte,
                  selection=None,cleanup=1,tolerance=50,tiny_holes=None,holes=0):
    """Work from the original file. A timeline effect may see a trimmed source."""
    clip = Clip.open(source)
    base = Path(base)
    suffix = ".png" if clip.still else ".mov"
    dest = base.parent / (base.name + suffix)
    if dest.exists():
        raise FileExistsError(f"Choose a new name. This file already exists:\n{dest}")
    if clip.still:
        reference = 0
    if not 0 <= reference < len(clip.pts):
        raise ValueError("Reference is outside the original movie. Set a source frame in the Inspector.")
    if selection is None:
        selection = [(x/100,y/100,1)]
        if nx >= 0:
            selection.append((nx/100,ny/100,0))
    points = pixels(selection,clip.width,clip.height)
    with TemporaryDirectory(prefix=".MaskFlow-",dir=dest.parent) as work:
        previous = projects.HOME
        try:
            projects.HOME = Path(work)
            from app.hybrid import decode
            name,size,_=decode(size)
            p = projects.Project(clip,Settings(model=name or "Small",size=size),index=reference)
            p.current.prompts[str(reference)] = {"points":points}
            p.current.effects = {"Grow / shrink":grow,"Feather":feather,"Invert":bool(invert),
                                 "Threshold":tolerance_threshold(tolerance), "Cleanup":cleanup,"Model size":size,
                                 "Preserve openings":tiny_holes is not None or bool(name),
                                 "Fill tiny holes":bool(tiny_holes),"Fill holes":holes}
            kind = (("Transparent PNG","Matte PNG") if clip.still else
                    ("ProRes 4444 MOV","Matte ProRes MOV"))[int(bool(matte))]
            p.export = dict(directory=work,name="maskflow",format=kind,audio=not clip.still)
            def accept(index,key,*_):
                if index == reference:
                    scores = projects.get(p.cache,key)
                    if scores.max()<128 or (scores.min()>=128 and any(not point[2] for point in points)):
                        raise ValueError("No subject isolated. Check the file frame and refine the blue selection.")
                p.current.masks[str(index)] = key
            control = Control()
            track(p,Engine(),"frame" if clip.still else "both",control,accept,logging.info)
            folder = export(p,control,lambda *_:None)
            # Windows rename fails if another job has already claimed this name.
            (folder / ("maskflow"+suffix)).rename(dest)
        finally:
            projects.HOME = previous
    return dest


def run_job(args):
    import re
    selection = None
    cleanup = 1
    tolerance = int(args[13]) if len(args) in (15,17) else 50
    tiny_holes,holes = None,0
    if len(args)==17:
        tiny_holes,holes=map(int,args[14:16])
        if tiny_holes not in (0,1) or not 0<=holes<=5000:
            raise ValueError("Invalid hole cleanup settings")
    if len(args) in (13,14,15,17):
        if len(args)>=14:
            cleanup = int(args[12])
            if cleanup not in (0,1,2):
                raise ValueError("Unknown mask cleanup mode")
        name = args[-1]
        if not re.fullmatch(r"MLP[0-9a-f]{1,4}\.tmp",name,re.I):
            raise ValueError("Invalid point job")
        job = HOME/name
        try:
            selection = decode_points(job.read_bytes())
        finally:
            job.unlink(missing_ok=True)
    elif len(args)!=12:
        raise ValueError("Unexpected export arguments")
    return render_source(args[0],args[1],*map(int,args[2:12]),selection=selection,cleanup=cleanup,tolerance=tolerance,
                         tiny_holes=tiny_holes,holes=holes)


if __name__ == "__main__":
    logging.basicConfig(filename=HOME/"export.log",level=logging.INFO)
    torch.set_num_threads(4)
    try:
        saved = run_job(sys.argv[1:])
    except Exception as exc:
        logging.exception("Source export failed")
        ctypes.windll.user32.MessageBoxW(None,str(exc),"Magic Larp export failed",0x10)
        sys.exit(1)
    ctypes.windll.user32.MessageBoxW(None,str(saved),"Magic Larp export complete",0x40)
