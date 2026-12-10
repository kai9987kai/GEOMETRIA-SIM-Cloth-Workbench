from dataclasses import asdict
import platform

import numpy as np

from . import __version__
from .bake import encode
from .physics import Simulation
from .scenes import digest
from .scenes import Mesh

MAX_FRAMES = 601


class Session:
    def __init__(self, settings, solver_names, model, receipt):
        self.mesh = Mesh(settings)
        self.receipt = receipt
        self.sims = [Simulation(self.mesh, name, model) for name in solver_names]
        self.model = model
        self.timeline = [([sim.state for sim in self.sims], [None] * len(self.sims), None)]
        self.cursor = 0
        self.failures = []

    def advance(self, drag):
        if self.cursor >= MAX_FRAMES - 1:
            raise ValueError("Recording is full. Bake this clip or reset the scene.")
        if drag is not None:
            vertex, coords = drag
            target = np.array(coords, dtype=float)
            if (type(vertex) is not int or not 0 <= vertex < len(self.mesh.x0)
                    or target.shape != (3,) or not np.isfinite(target).all() or np.abs(target).max() > 30):
                raise ValueError("Invalid drag target")
            drag = (vertex, target)
        states = [sim.state for sim in self.sims]
        metrics = [sim.step(drag) for sim in self.sims]
        if any(row["stop"] == "failed" for row in metrics):
            for sim, initial in zip(self.sims, states):
                sim.state = initial
            response = self.frame()
            response["failure"] = metrics
            self.failures.append(dict(index=self.cursor + 1, metrics=metrics,
                                      drag=[drag[0], drag[1].tolist()] if drag is not None else None))
            return response
        del self.timeline[self.cursor + 1:]
        self.timeline.append(([sim.state for sim in self.sims], metrics,
                              [drag[0], drag[1].tolist()] if drag is not None else None))
        self.cursor += 1
        return self.frame()

    def seek(self, index):
        if type(index) is not int or not 0 <= index < len(self.timeline):
            raise ValueError("Frame outside the recorded timeline")
        self.cursor = index
        for sim, state in zip(self.sims, self.timeline[index][0]):
            sim.state = state
        return self.frame()

    def frame(self, topology=False):
        states, metrics, _ = self.timeline[self.cursor]
        mesh = self.mesh
        frame = dict(index=self.cursor, last=len(self.timeline) - 1, time=states[0].time,
                     positions=[state.x.tolist() for state in states],
                     spheres=mesh.world(states[0].time)[1].tolist(), metrics=metrics,
                     delta_rms=float(np.sqrt(np.mean(np.sum((states[0].x - states[-1].x)**2, axis=1)))))
        if topology:
            frame |= dict(triangles=mesh.triangles.tolist(), edges=mesh.edges[:mesh.structural].tolist(),
                          rest=mesh.rest[:mesh.structural].tolist(),
                          pins=np.flatnonzero(mesh.pin).tolist(), settings=asdict(mesh.settings),
                          receipt=self.receipt)
        return frame

    def report(self):
        model = self.model.manifest if any(sim.learned for sim in self.sims) else None
        return dict(schema="forge-session-v1", forge=__version__, python=platform.python_version(),
                    numpy=np.__version__, platform=platform.platform(),
                    settings=asdict(self.mesh.settings), pack=self.receipt, model=model,
                    solvers=[dict(name=sim.solver, iterations=sim.iterations) for sim in self.sims],
                    final_position_sha256=[digest(state.x.astype("<f8", copy=False).tobytes())
                                           for state in self.timeline[-1][0]],
                    failures=self.failures, frames=[dict(metrics=metrics, drag=drag) for _, metrics, drag in self.timeline])

    def bake(self, index):
        if type(index) is not int or not 0 <= index < len(self.sims):
            raise ValueError("Unknown view")
        return encode(self.mesh, [states[index].x for states, _, _ in self.timeline],
                      self.sims[index].solver, dict(pack=self.receipt, through=len(self.timeline) - 1,
                       model=self.model.manifest["artifacts"] if self.sims[index].learned else None))
