import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from adaptive import download, kitti


def make_zip(items):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in items.items():
            archive.writestr(name, data)
    return buf.getvalue()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class DownloadTest(unittest.TestCase):
    def test_clip_and_resume(self):
        base = "dataset/sequences/00/"
        calib = make_zip({base + "calib.txt": b"params", base + "times.txt": b"0\n1\n2"})
        poses = make_zip({"dataset/poses/00.txt": b"pose"})
        # The ZIP index is only the tail. Frame order on disk need not be chronological.
        color = make_zip({base + f"image_2/{i:06d}.png": bytes([i]) * 200 for i in [2, 0, 1]})
        index = color[color.index(b"PK\x01\x02"):]
        calls = []

        def get(name, start=None, length=None):
            calls.append((name, start))
            if name == "color":
                return color[start:start + length]
            return {"poses": poses, "calib": calib}[name]

        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            kitti, get=get, COLOR_SIZE=len(color), INDEX_SIZE=len(index),
            INDEX_SHA=sha(index), CALIB_SHA=sha(calib), POSES_SHA=sha(poses)
        ):
            root = Path(tmp)
            kitti.download(root, ["00"], 1)
            calls.clear()
            kitti.download(root, ["00"], 2)
            self.assertEqual(len(calls), 1)
            folder = root / "00/image_2"
            self.assertEqual((folder / "000001.png").read_bytes(), bytes([1]) * 200)
            self.assertFalse((folder / "000002.png").exists())
            calls.clear()
            kitti.download(root, ["00"], 2)
            self.assertFalse(calls)
            (folder / "000001.png").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                kitti.download(root, ["00"], 2)

    def test_no_full_image_zip_if_range_ignored(self):
        response = io.BytesIO(b"full archive")
        response.status = 200
        with patch.object(kitti, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "HTTP Range"):
                kitti.get("color", 500, 300)

    def test_resume_only_after_valid_weight_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            path.with_suffix(".pth.part").write_bytes(b"abc")
            response = io.BytesIO(b"xyz")
            response.status = 206
            response.headers = {"Content-Range": "bytes 3-5/6"}
            with patch.object(download, "urlopen", return_value=response) as request:
                download.fetch("https://example.org", path, sha(b"abcxyz"), 6)
                self.assertEqual(request.call_args[0][0].headers["Range"], "bytes=3-")
                download.fetch("https://example.org", path, sha(b"abcxyz"), 6)
                request.assert_called_once()
            self.assertEqual(path.read_bytes(), b"abcxyz")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                download.fetch("https://example.org", path, sha(b"bad"), 6)
