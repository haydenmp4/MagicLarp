from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys

HOME = Path(os.environ.get("MASKFLOW_HOME", Path.home() / "AppData/Local/MaskFlow"))
# Upstream SHA256 values from the corresponding facebook/sam2.1-hiera-* LFS pages.
MODELS = {
    "Small": ("s", "small", "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"),
    "Tiny": ("t", "tiny", "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
    "Base Plus": ("b+", "base_plus", "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"),
    "Large": ("l", "large", "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"),
}
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def binary(name: str) -> str:
    path = next((HOME / "video").glob(f"*/bin/{name}.exe"), None) or shutil.which(name)
    if not path:
        raise FileNotFoundError(f"{name} missing. Run setup.bat.")
    return str(path)


def model_path(name: str) -> Path:
    return HOME / "models" / f"sam2.1_hiera_{MODELS[name][1]}.pt"


def valid(path: Path, digest: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def checkpoint(name: str, download: bool = False, check=lambda: None) -> Path:
    path = model_path(name)
    digest = MODELS[name][2]
    if valid(path, digest):
        return path
    if not download:
        raise ValueError(f"{name} missing or damaged. Download it in Settings.")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/" + path.name
    if "--install" in sys.argv:
        from .downloads import SIZES, download as fetch
        fetch(url, path, SIZES[name], digest)
        return path
    with subprocess.Popen(["curl.exe", "-fL", "--retry", "2", "--max-time", "1800",
                           url, "-o", str(part)], creationflags=HIDDEN) as process:
        try:
            while process.poll() is None:
                check()
                try:
                    process.wait(.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.terminate()
        if process.returncode:
            raise IOError("Model download failed. Check the connection and disk space.")
    if not valid(part, digest):
        raise ValueError(f"Bad SHA256 for {name}. Retry the download.")
    part.replace(path)
    return path


if __name__ == "__main__":
    import torch
    import torchvision
    import av
    import cv2
    import PySide6
    from sam2.build_sam import build_sam2_video_predictor

    print(sys.version, torch.__version__, torchvision.__version__, av.__version__,
          cv2.__version__, PySide6.__version__)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(), torch.cuda.mem_get_info(), torch.version.cuda)
        torch.ones(1, device="cuda")
    else:
        print("CUDA unavailable. Using CPU.")
    for executable in ("ffmpeg", "ffprobe"):
        print(subprocess.check_output([binary(executable), "-version"]).splitlines()[0])
    print(checkpoint("Small", "--install" in sys.argv))
    if "--install" in sys.argv:
        for name in ("Tiny","Base Plus","Large"):
            print(checkpoint(name,True))
