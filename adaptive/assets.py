"""Release identifiers shared by setup and inference."""
import hashlib

CUT3R_REF = "8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf"
SOURCE_SHA256 = "618b5eef3693cc57801752f855b6d591d117fce62bf86b100cca24e1232e9aed"
WEIGHT_SHA256 = "45f7e98a0a64dbeb54901ae2b878cd8cd125f20a4497316483f0bd6f109f8103"
WEIGHT_SIZE = 3173761006
WEIGHT_URL = "https://huggingface.co/blanchon/CUT3R/resolve/main/cut3r_512_dpt_4_64.pth"


def digest(path):
    """Hash large assets incrementally, including on Python versions before 3.11."""
    checksum = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()
