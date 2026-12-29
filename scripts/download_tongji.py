"""Download the Tongji contactless palmprint ROI images from the authors' Google Drive link.

Dataset page: https://cslinzhang.github.io/ContactlessPalm/ (Tongji University; 300 people, 600 palms,
2 sessions x 10 images). The images are NOT redistributed in this repository; cite the authors if you use them:
L. Zhang, L. Li, A. Yang, Y. Shen, M. Yang, "Towards contactless palmprint recognition: A novel device, a new
benchmark, and a collaborative representation based identification approach", Pattern Recognition, 2017.

Usage: python scripts/download_tongji.py data/tongji   (needs `pip install gdown` and `7z` or unzip)
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROI_FILE_ID = "1KZCXi6zAk5mZ1nQHFdeYHboAII3DOjls"


def main(dest: str) -> None:
    import gdown

    dest = Path(dest)
    roi = dest / "ROI"
    if (roi / "session1").is_dir() and (roi / "session2").is_dir():
        print(f"already present: {roi}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    archive = Path(gdown.download(id=ROI_FILE_ID, output=str(dest) + "/", quiet=False))
    raw = dest / "extracted"
    if shutil.which("7z"):
        subprocess.run(["7z", "x", "-y", f"-o{raw}", str(archive)], check=True, stdout=subprocess.DEVNULL)
    else:
        shutil.unpack_archive(str(archive), raw)
    s1 = next(p for p in raw.rglob("session1") if p.is_dir())
    roi.mkdir(exist_ok=True)
    for name in ("session1", "session2"):
        shutil.move(str(s1.parent / name), roi / name)
    shutil.rmtree(raw)
    archive.unlink()
    n = sum(1 for _ in roi.rglob("*.*"))
    print(f"{n} images in {roi}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/tongji")
