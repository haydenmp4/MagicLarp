from contextlib import ExitStack
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import cv2
import numpy as np
from app.video import Clip, Reader, is_still
from app.runtime import binary, HIDDEN
from app.refinement import combine, composite

IMAGES = ("Transparent PNG", "Matte PNG", "Solid PNG", "Image PNG")
MOVIES = ("ProRes 4444 MOV", "Matte ProRes MOV", "Solid MOV", "Image MOV", "Video MOV")


def formats(clip):
    return IMAGES if clip.still else MOVIES


def png(path, image):
    pixels = image
    if image.ndim == 3:
        pixels = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if image.shape[2]==4 else cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError("PNG encoding failed")
    path.write_bytes(data.tobytes())
    read = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if not np.array_equal(read, pixels):
        raise IOError(f"PNG verification failed for {path}")


def movie_args(clip, path, w, h, start, count, rate, audio):
    args = [binary("ffmpeg"), "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{w}x{h}", "-r", rate, "-i", "-"]
    if audio:
        if Fraction(rate) != Fraction(clip.rate):
            raise ValueError("Keep source frame rate to include audio.")
        args += ["-ss", str(clip.seconds(start)), "-t", str(count/clip.fps), "-i", clip.path,
                 "-map","0:v:0", "-map", "1:a:0?", "-c:a", "pcm_s16le"]
    args += ["-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709",
             "-c:v","prores_ks","-profile:v","4","-pix_fmt","yuva444p10le",str(path)]
    return args


def verify_movie(path, w, h, count):
    info = json.loads(subprocess.check_output(
        [binary("ffprobe"), "-v","error","-count_frames","-select_streams","v:0",
         "-show_streams","-of","json",str(path)], creationflags=HIDDEN))["streams"][0]
    if (info["width"],info["height"],int(info["nb_read_frames"])) != (w,h,count) or "yuva" not in info["pix_fmt"]:
        raise IOError("Movie verification failed. Check dimensions, alpha and frame count.")


def export(project, control, progress):
    opts, clip = project.export, project.clip
    start, end = project.start, project.end
    name, kind = opts["name"].strip(), opts["format"]
    if clip.still != is_still(clip.path) or kind not in formats(clip):
        raise ValueError("Choose a PNG for a still image or a MOV for video.")
    if clip.still and (start,end)!=(0,0):
        raise ValueError("A still image has only one frame.")
    if not re.fullmatch(r"[\w -]+", name):
        raise ValueError("Use letters, digits, spaces, hyphens or underscores in the output name.")
    objects = [obj for obj in project.objects if obj.visible]
    if not objects:
        raise ValueError("Show the objects you want to export.")
    indices = range(start,end+1)
    for obj in objects:
        missing = next((i for i in indices if str(i) not in obj.masks), None)
        if missing is not None:
            raise ValueError(f"{obj.name} has no mask at frame {missing}. Track or narrow the range.")
    groups = [[o] for o in objects] if opts.get("individual") else [objects]
    w,h = opts.get("size") or (clip.width,clip.height)
    rate = clip.rate if clip.still else opts.get("rate") or clip.rate
    if not 0 < float(Fraction(rate)) <= 1000:
        raise ValueError("Invalid frame rate")
    root = Path(opts["directory"])/name
    control.check()
    partial = root.with_name(name+".partial")
    if root.exists() or partial.exists():
        raise FileExistsError("That output or partial folder exists. Choose a new name.")
    movie = not clip.still
    output_indices = indices
    if movie and clip.vfr:
        # Conform elapsed presentation time to CFR, preserving the selected duration.
        last = clip.pts[end+1] if end+1<len(clip.pts) else clip.pts[0]+clip.duration
        tick = Fraction(clip.timebase)*Fraction(clip.rate)
        count = max(1,round((last-clip.pts[start])*tick))
        output_indices = [bisect_right(clip.pts, clip.pts[start]+j/tick, start,end+1)-1
                          for j in range(count)]
    if movie and (w%2 or h%2):
        raise ValueError("ProRes requires even dimensions here.")
    if movie:
        movie_args(clip,root,w,h,start,len(output_indices),rate,opts.get("audio"))
    partial.mkdir(parents=True)
    for g, group in enumerate(groups):
        dest = partial if len(groups)==1 else partial/f"object_{g+1:02}"
        dest.mkdir(exist_ok=True)
        with ExitStack() as stack:
            reader = stack.enter_context(Reader(clip))
            bg = 0
            if kind.startswith("Solid"):
                bg = np.float32(opts["color"])
            if kind.startswith("Image"):
                image = cv2.imdecode(np.fromfile(opts["background"],np.uint8),cv2.IMREAD_COLOR)
                bg = cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(w,h))
            if kind == "Video MOV":
                other = Clip.open(opts["background"],control.check)
                back = stack.enter_context(Reader(other))
            if movie:
                path = dest/(name+".mov")
                args = movie_args(clip,path,w,h,start,len(output_indices),rate,opts.get("audio"))
                process = subprocess.Popen(args,stdin=subprocess.PIPE,creationflags=HIDDEN)
            try:
                for ordinal,i in enumerate(output_indices):
                    control.check()
                    guide = reader.read(i) if any(obj.effects.get("Edge guide") for obj in group) else None
                    mask = combine(project.cache,group,i,(clip.height,clip.width),guide)
                    if clip.still:
                        mask = cv2.multiply(mask,reader.rgba[:,:,3],scale=1/255)
                    out = mask = cv2.resize(mask,(w,h))
                    if kind == "Matte ProRes MOV":
                        out = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGBA)
                    elif kind != "Matte PNG":
                        rgb = cv2.resize(reader.read(i),(w,h))
                        if kind == "Video MOV":
                            tick = (clip.seconds(i)-clip.seconds(start))/float(Fraction(other.timebase))
                            j = bisect_right(other.pts,other.pts[0]+tick%other.duration)-1
                            bg = cv2.resize(back.read(j),(w,h))
                        if kind in ("Transparent PNG","ProRes 4444 MOV"):
                            out = np.dstack([rgb,mask])
                        else:
                            out = composite(rgb,mask,bg)
                            if movie:
                                out = cv2.cvtColor(out,cv2.COLOR_RGB2RGBA)
                    if movie:
                        process.stdin.write(out.tobytes())
                    else:
                        png(dest/f"{name}.png",out)
                    progress(g*len(output_indices)+ordinal+1,len(output_indices)*len(groups))
            finally:
                if movie:
                    try:
                        process.stdin.close()
                    finally:
                        process.wait()
            if movie:
                if process.returncode:
                    raise IOError("ProRes encoding failed. Check FFmpeg and disk space.")
                verify_movie(path,w,h,len(output_indices))
    control.check()
    partial.rename(root)
    return root
