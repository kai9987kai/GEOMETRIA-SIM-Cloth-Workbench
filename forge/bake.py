"""Fixed-topology, metre-scale cache for Unity."""
from dataclasses import asdict
import json

import numpy as np

from .scenes import Mesh, Settings, digest

SCHEMA = "forge-cache-v1"
COORDINATES = "right-handed; x-right; y-up; z-toward-viewer"


def encode(mesh, positions, solver, metadata=None):
    rest = mesh.x0
    clip = dict(schema=SCHEMA, coordinates=COORDINATES, metersPerUnit=1.,
                source=dict(settings=asdict(mesh.settings), solver=solver, metadata=metadata),
                vertexCount=len(rest), triangleIndices=mesh.triangles.ravel().tolist(),
                frames=[dict(seconds=i * mesh.settings.dt, positions=x.ravel().tolist())
                        for i, x in enumerate(positions)])
    clip["frameCount"] = len(clip["frames"])
    clip["referenceVertex"] = int(np.argmax(np.abs(rest[:, 2])))
    clip["referencePosition"] = clip["frames"][0]["positions"][clip["referenceVertex"] * 3:clip["referenceVertex"] * 3 + 3]
    clip["frameZeroWidthMeters"] = float(np.ptp(np.asarray(positions[0])[:, 0]))
    validate(clip)
    return clip


def validate(clip):
    if clip["schema"] != SCHEMA or clip["coordinates"] != COORDINATES or clip["metersPerUnit"] != 1:
        raise ValueError("Unsupported clip conventions")
    mesh = Mesh(Settings(**clip["source"]["settings"]))
    n = clip["vertexCount"]
    if n != len(mesh.x0) or clip["triangleIndices"] != mesh.triangles.ravel().tolist():
        raise ValueError("Topology differs from declared scene")
    frames = clip["frames"]
    if not frames or len(frames) != clip["frameCount"]:
        raise ValueError("Frame count mismatch")
    for index, frame in enumerate(frames):
        data = np.asarray(frame["positions"])
        if data.shape != (n * 3,) or not np.isfinite(data).all():
            raise ValueError("Invalid frame")
        if abs(frame["seconds"] - index * mesh.settings.dt) > 1e-9:
            raise ValueError("Invalid frame time")
    vertices, triangles = to_unity(clip, 0)
    reference = np.asarray(clip["referencePosition"]) * [1, 1, -1]
    if not np.allclose(vertices[clip["referenceVertex"]], reference, atol=1e-8, rtol=0):
        raise ValueError("Orientation marker mismatch")
    if not np.isclose(np.ptp(vertices[:, 0]), clip["frameZeroWidthMeters"], atol=1e-8, rtol=0):
        raise ValueError("Scale marker mismatch")
    return dict(frames=len(frames), vertices=len(vertices), triangles=len(triangles),
                seconds=frames[-1]["seconds"], width_m=clip["frameZeroWidthMeters"],
                unity_reference=reference.tolist(), sha256=digest(json.dumps(clip, separators=(",", ":")).encode()))


def to_unity(clip, frame):
    vertices = np.asarray(clip["frames"][frame]["positions"], dtype=float).reshape(-1, 3) * [1, 1, -1]
    triangles = np.asarray(clip["triangleIndices"], dtype=np.int32).reshape(-1, 3)[:, [0, 2, 1]]
    return vertices, triangles
