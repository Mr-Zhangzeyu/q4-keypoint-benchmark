"""Learned keypoint detectors (SuperPoint, ALIKED) wrapped for pilot.py.

The wrapper mimics the small part of the OpenCV detector interface that
``pilot.detect_all`` uses: ``detect(gray)`` returns a list of ``cv2.KeyPoint``
(with ``response``), and ``compute(gray, kps)`` returns the descriptors.

No resizing is applied by the extractor (``resize=None``): the image is already
resized to the target maximum side by ``pilot.load_gray``, so both detectors see
exactly the same pixels as SIFT/ORB/AKAZE.
"""
import os
import sys
import shutil

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", os.path.join(HERE, "torch_cache"))
sys.path.insert(0, os.path.join(HERE, "third_party", "kornia_stub"))
sys.path.insert(0, os.path.join(HERE, "third_party", "LightGlue"))

import torch  # noqa: E402
from lightglue import SuperPoint, ALIKED  # noqa: E402


def _prepare_weights():
    cache = os.path.join(HERE, "torch_cache", "hub", "checkpoints")
    os.makedirs(cache, exist_ok=True)
    pairs = (
        ("weights/superpoint_v1.pth", "superpoint_v1.pth"),
        ("weights/aliked-n16.pth", "aliked-n16.pth"),
    )
    for src, name in pairs:
        dst = os.path.join(cache, name)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(HERE, src), dst)


class LearnedDetector:
    """SuperPoint / ALIKED with the OpenCV-like interface used by pilot.py."""

    def __init__(self, name, device=None):
        _prepare_weights()
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if name == "superpoint":
            self.model = SuperPoint(max_num_keypoints=None)
            self.norm = cv2.NORM_L2
        elif name == "aliked":
            # ALIKED uses -1 to mean "keep every keypoint above the threshold".
            self.model = ALIKED(max_num_keypoints=-1)
            self.norm = cv2.NORM_L2
        else:
            raise ValueError("unknown learned detector " + name)
        self.model = self.model.eval().to(self.device)
        self._pts = None
        self._desc = None

    @torch.no_grad()
    def detect(self, gray, mask=None):
        t = torch.from_numpy(gray).float()[None, None] / 255.0
        feats = self.model.extract(t.to(self.device), resize=None)
        pts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        scores = feats["keypoint_scores"][0].cpu().numpy().astype(np.float32)
        desc = feats["descriptors"][0].cpu().numpy().astype(np.float32)
        self._pts, self._desc = pts, desc
        return [
            cv2.KeyPoint(float(x), float(y), 1.0, response=float(s))
            for (x, y), s in zip(pts, scores)
        ]

    def compute(self, gray, kps):
        if self._desc is None:
            raise RuntimeError("compute() called before detect()")
        return kps, self._desc


if __name__ == "__main__":
    seq = sys.argv[1] if len(sys.argv) > 1 else None
    sys.path.insert(0, os.path.dirname(HERE))
    import pilot

    seq = seq or os.path.join(
        os.path.dirname(HERE), "data", "hpatches-sequences-release", "v_abstract"
    )
    gray, _ = pilot.load_gray(pilot.image_path(seq, 1), 640)
    for name in ("superpoint", "aliked"):
        det = LearnedDetector(name)
        pts, resp, des = pilot.detect_all(gray, det)
        print(f"{name:11s} n={len(pts):5d} desc={None if des is None else des.shape} "
              f"resp=[{resp.min():.4f},{resp.max():.4f}]")
