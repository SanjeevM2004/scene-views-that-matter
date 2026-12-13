"""ARKitScenes 3DOD readers: camera poses + intrinsics, meshes, 3D boxes, image orientation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from utils.paths import MANIFEST

# number of 90-degree counter-clockwise turns (np.rot90 k) that make a frame upright
ROT_K = {"Up": 0, "Left": 3, "Right": 1, "Down": 2}
LOWRES_HW = (192, 256)   # lowres_wide / lowres_depth frame size (H, W), sensor orientation


# --------------------------------------------------------------------------- poses
def axis_angle_to_R(w: np.ndarray) -> np.ndarray:
    """Rodrigues: (N,3) axis-angle -> (N,3,3) rotation matrices."""
    theta = np.linalg.norm(w, axis=1, keepdims=True)
    k = np.divide(w, theta, out=np.zeros_like(w), where=theta > 1e-12)
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zero = np.zeros_like(kx)
    Kx = np.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], axis=1).reshape(-1, 3, 3)
    th = theta[:, :, None]
    eye = np.broadcast_to(np.eye(3), Kx.shape)
    return eye + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def load_video(frames_dir: Path, vid: str):
    """Return frame names, camera-to-world rotations (N,3,3), camera centres (N,3), intrinsics (N,4)."""
    traj = np.loadtxt(frames_dir / "lowres_wide.traj")
    ts_traj = traj[:, 0]
    R_wc_to_cam = axis_angle_to_R(traj[:, 1:4])  # .traj is WORLD-TO-CAMERA
    t_w2c = traj[:, 4:7]

    names = sorted((p.name for p in (frames_dir / "lowres_depth").glob("*.png")),
                   key=lambda n: float(n[len(vid) + 1:-4]))
    ts_frames = np.array([float(n[len(vid) + 1:-4]) for n in names])

    # match each frame to the nearest pose timestamp
    idx = np.clip(np.searchsorted(ts_traj, ts_frames), 1, len(ts_traj) - 1)
    left_closer = (ts_frames - ts_traj[idx - 1]) < (ts_traj[idx] - ts_frames)
    idx = np.where(left_closer, idx - 1, idx)
    ok = np.abs(ts_traj[idx] - ts_frames) < 0.05
    names = [n for n, o in zip(names, ok) if o]
    idx = idx[ok]

    R = R_wc_to_cam[idx]
    R_c2w = np.transpose(R, (0, 2, 1))
    C = -np.einsum("nij,nj->ni", R_c2w, t_w2c[idx])  # camera centre in world

    intr = []
    for n in names:
        p = frames_dir / "lowres_wide_intrinsics" / (n[:-4] + ".pincam")
        if not p.exists():  # pincam names sometimes have fewer decimals; fall back to nearest
            p = min((frames_dir / "lowres_wide_intrinsics").glob("*.pincam"),
                    key=lambda q: abs(float(q.stem[len(vid) + 1:]) - float(n[len(vid) + 1:-4])))
        intr.append(np.loadtxt(p)[2:6])  # fx fy cx cy
    return names, R_c2w, C, np.array(intr)


# --------------------------------------------------------------------------- meshes
def read_ply_vertices(path: Path) -> np.ndarray:
    """Minimal PLY reader: vertex x, y, z (binary little-endian or ascii)."""
    tmap = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
            "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
            "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            header.append(line)
            if line == "end_header":
                break
        n_vert, props, in_vertex = 0, [], False
        for h in header:
            if h.startswith("element"):
                in_vertex = h.startswith("element vertex")
                if in_vertex:
                    n_vert = int(h.split()[-1])
            elif h.startswith("property") and in_vertex:
                props.append(h.split())
        if any("ascii" in h for h in header):
            v = np.loadtxt(f, max_rows=n_vert, usecols=(0, 1, 2))
            return v.astype(np.float64)
        dt = np.dtype([(p[2], "<" + tmap[p[1]]) for p in props])
        v = np.frombuffer(f.read(n_vert * dt.itemsize), dtype=dt, count=n_vert)
        return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def read_ply_mesh(path: Path):
    """Binary ARKit PLY -> vertices (N,3), vertex colours (N,3) uint8, triangles (F,3)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            header.append(line)
            if line == "end_header":
                break
        n_v = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
        n_f = int(next(h for h in header if h.startswith("element face")).split()[-1])
        vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1")])
        v = np.frombuffer(f.read(n_v * vdt.itemsize), dtype=vdt, count=n_v)
        fdt = np.dtype([("n", "u1"), ("i", "<i4", (3,))])
        fc = np.frombuffer(f.read(n_f * fdt.itemsize), dtype=fdt, count=n_f)
    assert (fc["n"] == 3).all(), "non-triangle face"
    return (np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64),
            np.stack([v["r"], v["g"], v["b"]], 1), fc["i"].astype(np.int64))


# --------------------------------------------------------------------------- 3D boxes
BOX_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def load_boxes(vdir: Path, vid: str):
    """Oriented boxes: rows of normalizedAxes are the box axes; axesLengths are full side lengths."""
    ann = json.load(open(vdir / f"{vid}_3dod_annotation.json"))
    boxes = []
    for o in ann["data"]:
        b = o["segments"]["obbAligned"]
        A = np.array(b["normalizedAxes"]).reshape(3, 3)
        L = np.array(b["axesLengths"]); m = np.array(b["centroid"])
        boxes.append(dict(label=o["label"], A=A, L=L, m=m, corners=m + (BOX_SIGNS * L / 2) @ A))
    return boxes


# --------------------------------------------------------------------------- manifest / orientation
def manifest_rows() -> dict:
    """video_id -> manifest row (split, space_group, sky_direction, ...); empty if no manifest."""
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="") as f:
        return {r["video_id"]: r for r in csv.DictReader(f)}


def sky_direction(vid: str) -> str:
    if MANIFEST.exists():
        with open(MANIFEST) as f:
            for r in csv.DictReader(f):
                if r["video_id"] == vid and r["sky_direction"] in ROT_K:
                    return r["sky_direction"]
    return "Up"


def rot_uv(u, v, W, H, k):
    """Pixel coords after np.rot90(img, k) (counter-clockwise turns), so points match the upright image."""
    for _ in range(k % 4):
        u, v, W, H = v, W - 1 - u, H, W
    return u, v
