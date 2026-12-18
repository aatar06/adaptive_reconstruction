"""Fetch KITTI odometry cam2 frames by byte range. Never unpack an entire drive."""
import hashlib
from http.client import IncompleteRead
import io
from concurrent.futures import ThreadPoolExecutor
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_"
CALIB_SHA = "fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075"
POSES_SHA = "a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1"
# The SHA-256-verified index covers the ZIP64 directory, offsets, sizes and per-file CRCs.
COLOR_SIZE = 68_989_244_961
INDEX_SIZE = 11_000_000
INDEX_SHA = "868fa7a6338654d51da8cefa3a6383de190ad390df69ecabd16ef0ea5e48d6ba"


def get(name, start=None, length=None):
    headers = {}
    if start is not None:
        end = min(COLOR_SIZE, start + length) - 1
        headers["Range"] = f"bytes={start}-{end}"
    request = Request(BASE + name + ".zip", headers=headers)
    for attempt in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                if start is not None:
                    expected = f"bytes {start}-{end}/{COLOR_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("KITTI requires HTTP Range. Refusing a full archive download.")
                data = response.read()
                if start is not None and len(data) != end - start + 1:
                    raise IncompleteRead(data)
                return data
        except (OSError, IncompleteRead):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs from KITTI: {path}. Use a clean data directory.")
        return
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    part.replace(path)


def cached(path, sha, name, *args):
    data = path.read_bytes() if path.exists() else get(name, *args)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Invalid KITTI {name} metadata: {path}")
    if not path.exists():
        save(path, data)
    return data


class Window(io.BytesIO):
    """Expose an in-memory slice at its original absolute ZIP64 offsets."""

    def load(self, offset, data):
        self.offset = offset
        super().__init__(data)

    def tell(self):
        return self.offset + super().tell()

    def seek(self, offset, whence=0):
        super().seek(offset - self.offset if whence == 0 else offset, whence)
        return self.tell()


def missing(archive, root, scene, frames):
    for index in range(frames):
        name = f"{index:06d}.png"
        path = root / scene / "image_2" / name
        info = archive.getinfo(f"dataset/sequences/{scene}/image_2/{name}")
        if not path.exists():
            yield path, info
        elif path.stat().st_size != info.file_size or zlib.crc32(path.read_bytes()) != info.CRC:
            raise ValueError(f"Corrupt or different image: {path}. Move it aside and retry.")


def frame_bytes(item):
    _, info = item
    # Include the local ZIP header, name and extra fields. zipfile checks the CRC.
    return get("color", info.header_offset, info.compress_size + 1024)


def download(root, scenes, frames):
    available = {f"{i:02d}" for i in range(11)}
    if not scenes or not set(scenes) <= available:
        raise ValueError("KITTI odometry training sequences must be in 00..10")
    if frames <= 0 or len(set(scenes)) != len(scenes):
        raise ValueError("Expected distinct drives and a positive frame count")
    cache = root / ".metadata"
    calib = cached(cache / "calib.zip", CALIB_SHA, "calib")
    poses = cached(cache / "poses.zip", POSES_SHA, "poses")
    start = COLOR_SIZE - INDEX_SIZE
    index = cached(cache / "color.index", INDEX_SHA, "color", start, INDEX_SIZE)
    window = Window()
    window.load(start, index)
    with zipfile.ZipFile(io.BytesIO(calib)) as calibration, \
            zipfile.ZipFile(io.BytesIO(poses)) as truth, zipfile.ZipFile(window) as images, \
            ThreadPoolExecutor(max_workers=8) as pool:
        for scene in scenes:
            folder = root / scene
            for name in ("calib.txt", "times.txt"):
                save(folder / name, calibration.read(f"dataset/sequences/{scene}/{name}"))
            save(folder / "poses.txt", truth.read(f"dataset/poses/{scene}.txt"))
            todo = list(missing(images, root, scene, frames))
            print(f"KITTI {scene}: fetching {len(todo)} of {frames} frames", flush=True)
            # Bound the memory used by parallel requests, decode one ZIP member at a time.
            for i in range(0, len(todo), 16):
                batch = todo[i:i + 16]
                for (path, info), data in zip(batch, pool.map(frame_bytes, batch)):
                    window.load(info.header_offset, data)
                    save(path, images.read(info))
    print(f"Verified {len(scenes) * frames} KITTI frames in {root}", flush=True)
