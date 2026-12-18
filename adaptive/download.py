"""Prepare the pinned CUT3R release and the part of KITTI used by the config."""
import argparse
from http.client import IncompleteRead
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

from .assets import CUT3R_REF, SOURCE_SHA256, WEIGHT_SHA256, WEIGHT_SIZE, WEIGHT_URL, digest


def fetch(url, path, sha256, size=None):
    """Resume a partial file. Only a verified download can become a final file."""
    if path.exists():
        if digest(path) != sha256:
            raise ValueError(f"Checksum mismatch in {path}. Move it aside and retry.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    part = path.with_suffix(path.suffix + ".part")
    if size and part.exists() and part.stat().st_size >= size:
        if digest(part) == sha256:
            return part.replace(path)
        part.unlink()
    for attempt in range(5):
        start = part.stat().st_size if size and part.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                resume = response.status == 206
                if resume and (not size or response.headers.get("Content-Range") !=
                               f"bytes {start}-{size-1}/{size}"):
                    raise ValueError("Unexpected range for model weights")
                with part.open("ab" if resume else "wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            if size and part.stat().st_size != size:
                raise IncompleteRead(b"")
            break
        except (OSError, IncompleteRead) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code in (401, 403, 404):
                raise
            time.sleep(2 ** attempt)
    if digest(part) != sha256:
        part.unlink()
        raise ValueError(f"Downloaded {path.name} failed SHA-256 verification")
    return part.replace(path)


def source(root):
    marker = root / ".revision"
    if (root / "src/dust3r/model.py").is_file():
        if marker.is_file() and marker.read_text().strip() == CUT3R_REF:
            return
        if (root / ".git").exists():
            import subprocess
            ref = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
            if ref.strip() == CUT3R_REF:
                return
        raise ValueError(f"Unexpected CUT3R source in {root}")
    url = f"https://codeload.github.com/CUT3R/CUT3R/tar.gz/{CUT3R_REF}"
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as folder:
        archive = fetch(url, Path(folder) / "cut3r.tar.gz", SOURCE_SHA256)
        tree = Path(folder) / f"CUT3R-{CUT3R_REF}"
        with tarfile.open(archive) as tar:
            keep = (m for m in tar if m.name.startswith(f"{tree.name}/src/")
                    or m.name == f"{tree.name}/LICENSE")
            tar.extractall(folder, members=keep, filter="data")
        if not (tree / "src/dust3r/model.py").is_file():
            raise ValueError("Incomplete CUT3R source")
        (tree / ".revision").write_text(CUT3R_REF)
        tree.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="all",
                        choices=("all", "source", "model", "weights", "kitti"))
    parser.add_argument("--config", type=Path, default=Path("configs/kitti.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    rgb = cfg["rgb"]
    if args.target in ("all", "model", "source"):
        source(Path(os.getenv("CUT3R_ROOT", rgb["cut3r"])).expanduser())
    if args.target in ("all", "model", "weights"):
        weights = Path(os.getenv("CUT3R_WEIGHTS", rgb["checkpoint"])).expanduser()
        fetch(WEIGHT_URL, weights, WEIGHT_SHA256, WEIGHT_SIZE)
        print("CUT3R weights verified", flush=True)
    if args.target in ("all", "kitti"):
        from .kitti import download
        download(Path(os.getenv("KITTI_ROOT", rgb["root"])).expanduser(),
                 cfg["scenes"], cfg["frames"])


if __name__ == "__main__":
    main()
