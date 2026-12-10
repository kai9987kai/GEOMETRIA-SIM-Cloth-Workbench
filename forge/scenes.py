from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = dict(scene="panel", rows=12, cols=15, family="slash", motion="sine",
               stiffness=2600., damping=.025, speed=1., seed=23)


@dataclass(frozen=True)
class Settings:
    scene: str = "panel"
    rows: int = 12
    cols: int = 15
    family: str = "slash"
    motion: str = "sine"
    stiffness: float = 2600.
    damping: float = .025
    speed: float = 1.
    seed: int = 23
    dt: float = 1 / 60

    def __post_init__(self):
        if self.scene not in ("panel", "flag", "cape") or self.family not in ("slash", "alternating", "cross"):
            raise ValueError("Unknown scene or mesh family")
        if self.motion not in ("sine", "sweep", "pulse"):
            raise ValueError("Unknown motion")
        if type(self.rows) is not int or type(self.cols) is not int or not (3 <= self.rows <= 33 and 3 <= self.cols <= 33):
            raise ValueError("Mesh dimensions must be integers in [3, 33]")
        for value, low, high in ((self.stiffness, 20, 100000), (self.damping, 0, .99),
                                 (self.speed, 0, 20), (self.dt, .001, .05)):
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError("Settings outside supported bounds")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be a 32-bit unsigned integer")


class Mesh:
    def __init__(self, settings):
        self.settings = s = settings
        points = []
        for row in range(s.rows):
            v = row / (s.rows - 1)
            for col in range(s.cols):
                u = col / (s.cols - 1)
                if s.scene == "panel":
                    points.append([(u - .5) * 3.3, 2.35, (v - .5) * 2.65])
                elif s.scene == "flag":
                    points.append([(u - .5) * 3.35, 3.10 - v * 1.8, .025 * np.sin(u * 8)])
                else:
                    points.append([(u - .5) * (1.18 + 1.24 * v), 3.05 - 2.23 * v,
                                   -.50 - .55 * v - .09 * np.cos(u * 6.28) * v])
        triangles, bend = [], set()
        for row in range(s.rows):
            for col in range(s.cols):
                a = row * s.cols + col
                if col + 2 < s.cols:
                    bend.add((a, a + 2))
                if row + 2 < s.rows:
                    bend.add((a, a + 2 * s.cols))
                if row == s.rows - 1 or col == s.cols - 1:
                    continue
                b, c, d = a + 1, a + s.cols, a + s.cols + 1
                if s.family == "cross":
                    e = len(points)
                    points.append(np.mean([points[a], points[b], points[c], points[d]], axis=0))
                    triangles.extend([(a, c, e), (c, d, e), (d, b, e), (b, a, e)])
                elif s.family == "alternating" and (row + col) % 2:
                    triangles.extend([(a, c, b), (c, d, b)])
                else:
                    triangles.extend([(a, c, d), (a, d, b)])
        structural = {tuple(sorted((t[k], t[(k + 1) % 3]))) for t in triangles for k in range(3)}
        self.x0 = np.asarray(points, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.edges = np.asarray(sorted(structural) + sorted(bend - structural))
        self.i, self.j = self.edges.T.copy()
        self.structural = len(structural)
        self.rest = np.linalg.norm(self.x0[self.i] - self.x0[self.j], axis=1)
        self.k = np.full(len(self.i), s.stiffness, dtype=float)
        self.k[self.structural:] *= .065
        # Area-lumped masses with mean 1 for comparable resolution experiments.
        a, b, c = self.x0[self.triangles].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
        self.mass = np.bincount(self.triangles.ravel(), np.repeat(area, 3))
        self.mass /= self.mass.mean()
        self.pin = np.zeros(len(points), dtype=bool)
        if s.scene == "panel":
            self.pin[[0, s.cols - 1]] = True
        elif s.scene == "flag":
            self.pin[:s.rows * s.cols:s.cols] = True
        else:
            self.pin[:s.cols] = True
        self.inv = np.where(self.pin, 0., 1 / self.mass)
        colors = []
        for edge, (i, j) in enumerate(self.edges):
            for used, edges in colors:
                if i not in used and j not in used:
                    used.update((i, j))
                    edges.append(edge)
                    break
            else:
                colors.append(({i, j}, [edge]))
        self.groups = []
        for _, edges in colors:
            e = np.asarray(edges)
            self.groups.append((e, self.i[e], self.j[e], self.rest[e], self.k[e]))

    def world(self, time):
        s = self.settings
        t = time * s.speed
        phase = (s.seed % 997) * .0063
        motions = {"sine": np.sin(2.1 * t + phase), "sweep": np.sin(1.3 * t + phase + .65 * np.sin(2.9 * t)),
                   "pulse": np.tanh(4 * np.sin(2.7 * t + phase))}
        sway = motions[s.motion]
        rig = np.zeros(3)
        if s.scene == "panel":
            spheres = np.array([[.86 * sway, 1.04 + .16 * np.cos(2 * t), .06, .72],
                                [-.92, .70, -.66 + .23 * sway, .41]])
            wind = np.array([.2 * sway, 0., .55 * np.sin(1.2 * t)])
        elif s.scene == "flag":
            spheres = np.empty((0, 4))
            wind = np.array([2.8, .95 * np.sin(2.5 * t), 7.3 * np.cos(4 * t + phase)])
        else:
            rig = np.array([.46 * sway, .07 * np.sin(3.8 * t), .42 * np.sin(1.8 * t + phase)])
            spheres = np.array([[0., 2.36, .14, .63], [0., 1.47, .13, .47]])
            spheres[:, :3] += rig
            wind = np.array([1.2 * sway, .25, -3.8 - 2.8 * np.cos(3.2 * t)])
        return self.x0[self.pin] + rig, spheres, wind


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Packs:
    """A bounded, byte-accounted local scene cache."""
    def __init__(self, directory=None, capacity=2):
        if capacity < 1:
            raise ValueError("Pack capacity must be positive")
        self.directory = Path(directory) if directory else ROOT / "packs"
        self.capacity = capacity
        self.cache = {}
        self.bytes_read = 0
        try:
            raw = (self.directory / "index.json").read_bytes()
            self.bytes_read += len(raw)
            index = json.loads(raw)
            self.index = index["packs"] if index["version"] == 1 and isinstance(index["packs"], dict) else {}
        except (OSError, ValueError, KeyError, TypeError):
            self.index = {}

    def load(self, scene, overrides=None):
        if scene not in ("panel", "flag", "cape"):
            raise ValueError("Unknown scene pack")
        try:
            cached = self.cache.pop(scene, None)
            if cached:
                config, receipt = cached
                receipt = dict(receipt, hit=True)
            else:
                info = self.index[scene]
                filename = scene + ".json"
                raw = (self.directory / filename).read_bytes()
                self.bytes_read += len(raw)
                if len(raw) != info["bytes"] or digest(raw) != info["sha256"]:
                    raise ValueError("Checksum mismatch")
                pack = json.loads(raw)
                config = pack["settings"]
                if pack["version"] != 1 or config["scene"] != scene:
                    raise ValueError("Wrong pack schema")
                Settings(**config)
                receipt = dict(file=filename, sha256=digest(raw), hit=False, fallback=None, requested=scene)
            self.cache[scene] = config, receipt
            if len(self.cache) > self.capacity:
                del self.cache[next(iter(self.cache))]
        except (OSError, ValueError, KeyError, TypeError) as error:
            config = BUNDLED
            receipt = dict(file=None, sha256=None, hit=False, fallback=str(error), requested=scene)
        return Settings(**(config | (overrides or {}))), receipt
