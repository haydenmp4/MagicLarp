"""Bounded, resumable installer transfers. Only verified files become visible."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
from http.client import HTTPException
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

WHEEL = "torch-2.7.1+cu128-cp311-cp311-win_amd64.whl"
TORCH_HASH = "138c66dcd0ed2f07aafba3ed8b7958e2bed893694990e0b4b55b6b2b4a336aa6"
SIZES = {"Small": 184416285, "Tiny": 156008466, "Base Plus": 323606802, "Large": 898083611}


class NoRanges(Exception):
    pass


def piece(url, size, start, length):
    end = start + length - 1
    for attempt in range(3):
        try:
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=45) as response:
                if (response.status != 206 or
                        response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                    raise NoRanges
                data = response.read(length + 1)
                if len(data) != length:
                    raise IOError("Incomplete transfer")
                return data
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def download(url, path, size, digest, chunk=16 << 20, workers=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".partial")
    journal = path.with_name(path.name + f".{digest}.{chunk}.map")

    def verified(file):
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest

    if path.is_file() and verified(path):
        return
    done = set()
    if part.exists() and journal.exists():
        done = set(journal.read_text("ascii").splitlines())
    pending = [i for i in range(0, size, chunk) if str(i) not in done]
    complete = size - sum(min(chunk, size-i) for i in pending)
    print(f"{path.name}: {complete/1e6:.0f} of {size/1e6:.0f} MB ready", flush=True)
    started = time.monotonic()
    initial = complete
    try:
        with part.open("r+b" if done else "w+b") as out, journal.open("a" if done else "w") as log:
            with ThreadPoolExecutor(workers) as pool:
                # Submit only one piece per lane to bound memory on slow disks.
                waiting = {}
                offsets = iter(pending)
                def submit():
                    i = next(offsets, None)
                    if i is not None:
                        waiting[pool.submit(piece, url, size, i, min(chunk, size-i))] = i
                for _ in range(workers):
                    submit()
                while waiting:
                    future = next(iter(wait(waiting, return_when=FIRST_COMPLETED).done))
                    i = waiting.pop(future)
                    data = future.result()
                    out.seek(i)
                    out.write(data)
                    out.flush()
                    print(i, file=log, flush=True)
                    complete += len(data)
                    speed = (complete-initial)/1e6/max(.001, time.monotonic()-started)
                    print(f"{complete/size:5.1%}  {speed:.2f} MB/s", flush=True)
                    submit()
        if not verified(part):
            raise NoRanges
    except NoRanges:
        journal.unlink(missing_ok=True)
        print("Retrying with a single verified download.", flush=True)
        subprocess.run(["curl.exe", "-fL", "--retry", "3", "--speed-limit", "1024",
                        "--speed-time", "90", "-o", str(part), url], check=True)
        if not verified(part):
            raise ValueError(f"Checksum failed for {path.name}")
    part.replace(path)
    journal.unlink(missing_ok=True)


if __name__ == "__main__":
    download("https://download.pytorch.org/whl/cu128/" + WHEEL.replace("+", "%2B"),
             Path(sys.argv[1]) / WHEEL, 3273066072, TORCH_HASH)
