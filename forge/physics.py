from dataclasses import dataclass
from time import perf_counter

import numpy as np

FLOOR = .025
SKIN = .006
CONTACT_TOL = .0001
RESIDUAL_TOL = .00035
SOLVERS = ("fixed", "adaptive", "implicit", "learned", "specialized", "int8", "int4", "webgpu")


def length(v):
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def segment_distance(a, b):
    direction = b - a
    speed2 = np.einsum("ij,ij->i", direction, direction)
    u = np.clip(-np.einsum("ij,ij->i", a, direction) / np.maximum(speed2, 1e-24), 0., 1.)
    return length(a + u[:, None] * direction)


def violation(start, end, before, after):
    depth = max(0., FLOOR - float(min(start[:, 1].min(), end[:, 1].min())))
    for c0, c1 in zip(before, after):
        depth = max(depth, float(c1[3] + SKIN -
                                segment_distance(start - c0[:3], end - c1[:3]).min()))
    return depth


def project(start, target, before, after):
    """Slide at first time of impact in moving-sphere relative coordinates."""
    end = target.copy()
    end[:, 1] = np.maximum(FLOOR, end[:, 1])
    for c0, c1 in zip(before, after):
        a, b = start - c0[:3], end - c1[:3]
        radius = c1[3] + SKIN
        hit = segment_distance(a, b) < radius - CONTACT_TOL / 4
        if not hit.any():
            continue
        origin, dest = a[hit], b[hit]
        delta = dest - origin
        qa = np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-24)
        qb = np.einsum("ij,ij->i", origin, delta)
        qc = np.einsum("ij,ij->i", origin, origin) - radius**2
        toi = np.clip((-qb - np.sqrt(np.maximum(qb**2 - qa * qc, 0.))) / qa, 0., 1.)
        impact = origin + delta * toi[:, None]
        normal = impact / np.maximum(length(impact)[:, None], 1e-12)
        normal[length(impact) < 1e-12] = (0., 1., 0.)
        remainder = dest - impact
        inward = np.minimum(np.einsum("ij,ij->i", remainder, normal), 0.)
        end[hit] = c1[:3] + (radius + 1e-6) * normal + remainder - inward[:, None] * normal
    end[:, 1] = np.maximum(FLOOR, end[:, 1])
    return end


def geometry(mesh, x):
    d = x[mesh.i] - x[mesh.j]
    distances = length(d)
    return d, distances, distances - mesh.rest


def objective(mesh, x, predicted, dt, gradient=True):
    d, distances, extension = geometry(mesh, x)
    inertia = mesh.mass / dt**2
    difference = x - predicted
    energy = .5 * (np.sum(inertia[:, None] * difference**2) + np.dot(mesh.k, extension**2))
    if not gradient:
        return float(energy)
    force = d * (mesh.k * extension / np.maximum(distances, 1e-12))[:, None]
    g = inertia[:, None] * difference
    for axis in range(3):
        g[:, axis] += (np.bincount(mesh.i, force[:, axis], minlength=len(x)) -
                       np.bincount(mesh.j, force[:, axis], minlength=len(x)))
    g[mesh.pin] = 0.
    return float(energy), g, extension


def diagonal(mesh, dt):
    n = len(mesh.x0)
    return (mesh.mass / dt**2 + np.bincount(mesh.i, mesh.k, minlength=n) +
            np.bincount(mesh.j, mesh.k, minlength=n))


def features(mesh, x, gradient, extension, spheres, diag, progress, dst):
    strain = np.abs(extension / mesh.rest)
    local = np.zeros(len(x))
    np.maximum.at(local, mesh.i, strain)
    np.maximum.at(local, mesh.j, strain)
    clearance = x[:, 1] - FLOOR
    for sphere in spheres:
        clearance = np.minimum(clearance, length(x - sphere[:3]) - sphere[3] - SKIN)
    dst[:, 0] = mesh.mass
    dst[:, 1] = np.minimum(local * 4, 3.)
    dst[:, 2] = np.minimum(length(gradient / diag[:, None]) * 25, 3.)
    dst[:, 3] = np.clip(clearance * 2., 0., 2.)
    dst[:, 4] = progress
    dst[:, 5] = (mesh.mass / mesh.settings.dt**2) / diag


@dataclass
class State:
    x: np.ndarray
    v: np.ndarray
    time: float = 0.


class Simulation:
    def __init__(self, mesh, solver="adaptive", model=None, iterations=None, time_budget_ms=None,
                 residual_tolerance=RESIDUAL_TOL):
        if solver not in SOLVERS:
            raise ValueError("Unknown solver")
        if iterations is not None and (type(iterations) is not int or not 1 <= iterations <= 300):
            raise ValueError("Iteration budget must be in [1, 300]")
        if time_budget_ms is not None and (not np.isfinite(time_budget_ms) or time_budget_ms <= 0):
            raise ValueError("The time budget must be positive")
        self.mesh, self.solver, self.model = mesh, solver, model
        self.iterations = iterations or (9 if solver in SOLVERS[:2] else 20)
        self.time_budget_ms = time_budget_ms
        self.residual_tolerance = residual_tolerance
        self.learned = solver in SOLVERS[3:]
        if self.learned and self.model is None:
            raise ValueError("A learned solver requires a verified model")
        if solver == "webgpu":
            model.gpu.prepare(len(mesh.x0))
        self.inputs = np.empty((len(mesh.x0), 6), dtype=np.float32)
        self.scales = np.empty(len(mesh.x0), dtype=np.float32)
        x = mesh.x0.copy()
        x[mesh.pin] = mesh.world(0.)[0]
        self.state = State(x, np.zeros_like(x))

    def _solve(self, state, dt, drag, stats, deadline):
        mesh = self.mesh
        start = state.x
        _, before, _ = mesh.world(state.time)
        pins, spheres, wind = mesh.world(state.time + dt)
        acceleration = np.array([0., -9.81, 0.]) + wind
        predicted = start + dt * ((1 - mesh.settings.damping)**(dt / mesh.settings.dt)) * state.v + dt**2 * acceleration
        if drag is not None:
            idx, target = drag
            if not mesh.pin[idx]:
                pull = target - predicted[idx]
                predicted[idx] += pull * min(.24, .095 / max(1e-12, np.linalg.norm(pull)))
        predicted[mesh.pin] = pins
        diag = diagonal(mesh, dt)

        def contact(target):
            began = perf_counter()
            result = project(start, target, before, spheres)
            result[mesh.pin] = pins
            depth = violation(start, result, before, spheres)
            stats["contact"] += perf_counter() - began
            return result, depth

        x, depth = contact(predicted)
        if depth > CONTACT_TOL or not np.isfinite(x).all():
            return None, "invalid_prediction", None
        began = perf_counter()
        energy, gradient, extension = objective(mesh, x, predicted, dt)
        stats["objective"] += perf_counter() - began
        reason = "iteration_budget"
        lam = np.zeros(len(mesh.i)) if self.solver in SOLVERS[:2] else None
        for k in range(self.iterations):
            if deadline is not None and perf_counter() >= deadline:
                reason = "time_budget"
                break
            began = perf_counter()
            if lam is not None:
                current = x.copy()
                for e, i, j, rest, stiffness in mesh.groups:
                    d = current[i] - current[j]
                    size = np.maximum(length(d), 1e-12)
                    alpha = 1 / (stiffness * dt**2)
                    delta = (rest - size - alpha * lam[e]) / (mesh.inv[i] + mesh.inv[j] + alpha)
                    lam[e] += delta
                    correction = (delta / size)[:, None] * d
                    current[i] += mesh.inv[i, None] * correction
                    current[j] -= mesh.inv[j, None] * correction
                stats["update"] += perf_counter() - began
                current, depth = contact(current)
                if depth > CONTACT_TOL or not np.isfinite(current).all():
                    return None, "invalid_xpbd", None
                residual = float(length(current - x).max())
                x = current
                stats["iterations"] += 1
                if self.solver == "adaptive" and residual <= self.residual_tolerance:
                    reason = "converged"
                    break
                continue

            direction = -gradient / diag[:, None]
            # A unit projected conventional step gives the common stationarity test.
            trial, trial_depth = contact(x + direction)
            residual = float(length(trial - x).max())
            if residual <= self.residual_tolerance and trial_depth <= CONTACT_TOL:
                reason = "converged"
                break

            def checked(step):
                for weight in (1., .5, .25, .125, .0625, .03125):
                    candidate, depth = contact(x + weight * step)
                    begin = perf_counter()
                    arc_depth = violation(x, candidate, spheres, spheres)
                    stats["contact"] += perf_counter() - begin
                    if max(depth, arc_depth) > CONTACT_TOL or not np.isfinite(candidate).all():
                        continue
                    begin = perf_counter()
                    candidate_energy = objective(mesh, candidate, predicted, dt, False)
                    stats["objective"] += perf_counter() - begin
                    slope = float(np.sum(gradient * (candidate - x)))
                    if np.isfinite(candidate_energy) and slope < 0 and candidate_energy <= energy + .0001 * slope:
                        return candidate, weight
                return None, None

            accepted = None
            if self.learned:
                begin = perf_counter()
                features(mesh, x, gradient, extension, spheres, diag, k / max(1, self.iterations - 1), self.inputs)
                stats["features"] += perf_counter() - begin
                begin = perf_counter()
                scales = self.model.predict(self.inputs, self.solver, self.scales)
                stats["inference"] += perf_counter() - begin
                stats["proposals"] += 1
                if np.isfinite(scales).all():
                    accepted, weight = checked(np.clip(scales, .25, 2.5)[:, None] * direction)
                if accepted is None:
                    stats["decisions"].append(["learned", None])
                    stats["rejected"] += 1
                    stats["fallback"] += 1
                else:
                    stats["decisions"].append(["learned", weight])
            if accepted is None:
                accepted, weight = checked(direction)
                stats["decisions"].append(["conventional", weight])
            if accepted is None:
                return None, "descent_failed", None
            begin = perf_counter()
            x = accepted
            energy, gradient, extension = objective(mesh, x, predicted, dt)
            stats["objective"] += perf_counter() - begin
            stats["iterations"] += 1
        if lam is None:
            trial, trial_depth = contact(x - gradient / diag[:, None])
            residual = float(length(trial - x).max())
            if residual <= self.residual_tolerance and trial_depth <= CONTACT_TOL:
                reason = "converged"
        else:
            energy, gradient, _ = objective(mesh, x, predicted, dt)
            correction, _ = contact(x - gradient / diag[:, None])
            residual = float(length(correction - x).max())
        begin = perf_counter()
        _, distance, _ = geometry(mesh, x)
        stretch = float(np.abs(distance[:mesh.structural] / mesh.rest[:mesh.structural] - 1).max())
        penetration = violation(start, x, before, spheres)
        contact_count = int(np.count_nonzero(x[:, 1] <= FLOOR + .0002))
        for c in spheres:
            contact_count += int(np.count_nonzero(length(x - c[:3]) <= c[3] + SKIN + .0002))
        result = State(x, (x - start) / dt, state.time + dt)
        stats["update"] += perf_counter() - begin
        return result, reason, dict(residual=residual, energy=energy, stretch=stretch,
                                    penetration=penetration, contacts=contact_count)

    def step(self, drag=None):
        begin = perf_counter()
        deadline = None if self.time_budget_ms is None else begin + self.time_budget_ms / 1000
        stats = dict(contact=0., objective=0., features=0., inference=0., update=0.,
                     proposals=0, rejected=0, fallback=0, iterations=0, decisions=[])
        failures = []
        metric = None
        result = None
        reason = "failed"
        for substeps in (1, 2, 4):
            trial = self.state
            summaries = []
            results = []
            for _ in range(substeps):
                trial, stop, metrics = self._solve(trial, self.mesh.settings.dt / substeps, drag, stats, deadline)
                if trial is None:
                    failures.append(stop)
                    break
                summaries.append(stop)
                results.append(metrics)
            if trial is not None:
                result = trial
                metric = results[-1] | {key: max(row[key] for row in results)
                                        for key in ("stretch", "penetration", "residual")}
                if all(stop == "converged" for stop in summaries):
                    reason = "converged"
                else:
                    reason = "time_budget" if "time_budget" in summaries else "iteration_budget"
                break
            if deadline is not None and perf_counter() >= deadline:
                break
        if result is not None:
            self.state = result
        if metric is None:
            metric = dict(residual=None, energy=None, stretch=None, penetration=None, contacts=None)
        stages = {name: round(stats.pop(name) * 1000, 5)
                  for name in ("contact", "objective", "features", "inference", "update")}
        return metric | stats | dict(stop=reason, substeps=substeps if result is not None else 0,
                                     retries=failures, ms=(perf_counter() - begin) * 1000, stages=stages)
