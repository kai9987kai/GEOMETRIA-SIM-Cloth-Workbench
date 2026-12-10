"""Energy-only training over short unrolled local preconditioner updates."""
import argparse
import json

import numpy as np

from .model import MODEL, export
from .physics import FLOOR, SKIN, Simulation, diagonal, features, objective, project
from .scenes import Mesh, ROOT, Settings, digest


def samples(seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        scene = ("panel", "flag", "cape")[index % 3]
        mesh = Mesh(Settings(scene=scene, rows=int(rng.integers(5, 9)),
                             cols=int(rng.integers(5, 9)), stiffness=float(rng.uniform(1400, 4500)),
                             speed=float(rng.uniform(.5, 1.8)), seed=int(rng.integers(1, 100000))))
        sim = Simulation(mesh, "adaptive", iterations=5)
        for _ in range(int(rng.integers(3, 36))):
            sim.step()
        state = sim.state
        dt = mesh.settings.dt
        _, before, _ = mesh.world(state.time)
        pins, spheres, wind = mesh.world(state.time + dt)
        y = state.x + dt * state.v * (1 - mesh.settings.damping) + dt**2 * (wind + [0, -9.81, 0])
        y += rng.normal(0, .009, size=y.shape)
        y[mesh.pin] = pins
        x = project(state.x, y, before, spheres)
        x[mesh.pin] = pins
        yield mesh, x, y, spheres


def train(epochs, count, seed, destination):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 1))
    with torch.no_grad():
        network[-1].weight.mul_(.1)
        network[-1].bias.zero_()
    optimizer = torch.optim.Adam(network.parameters(), lr=.004)
    protocol = (ROOT / "evidence" / "protocol.json").read_bytes()
    batch = list(samples(seed, count))
    rng = np.random.default_rng(seed)
    means = []
    for epoch in range(epochs):
        history = []
        for idx in rng.permutation(len(batch)):
            mesh, x0, predicted, spheres = batch[idx]
            dt = mesh.settings.dt
            diag = diagonal(mesh, dt)
            M = torch.tensor(mesh.mass / dt**2, dtype=torch.float32)
            Y = torch.tensor(predicted, dtype=torch.float32)
            D = torch.tensor(diag, dtype=torch.float32)
            rest = torch.tensor(mesh.rest, dtype=torch.float32)
            stiffness = torch.tensor(mesh.k, dtype=torch.float32)
            i, j, free = torch.tensor(mesh.i), torch.tensor(mesh.j), torch.tensor(~mesh.pin)
            x = torch.tensor(x0, dtype=torch.float32)

            def energy(pos):
                vector = pos[i] - pos[j]
                dist = torch.linalg.vector_norm(vector, dim=1).clamp_min(1e-8)
                extension = dist - rest
                value = ((M[:, None] * (pos - Y).square()).sum() + (stiffness * extension.square()).sum()) / 2
                return value, vector, dist, extension

            baseline = max(objective(mesh, x0, predicted, dt, False), 1e-7)
            loss = 0.
            for iteration in range(4):
                _, vector, dist, extension = energy(x)
                force = vector * (stiffness * extension / dist)[:, None]
                g = (M[:, None] * (x - Y)).index_add(0, i, force).index_add(0, j, -force)
                g = g * free[:, None]
                inputs = np.empty((len(x0), 6), dtype=np.float32)
                features(mesh, x.detach().numpy(), g.detach().numpy(), extension.detach().numpy(),
                         spheres, diag, iteration / 3, inputs)
                preconditioner = (1 + network(torch.from_numpy(inputs))).clamp(.25, 2.5)
                target = x - preconditioner * g / D[:, None]
                # Physics projection in the forward pass, identity straight-through derivative.
                projected = project(x.detach().numpy(), target.detach().numpy(), spheres, spheres)
                target = target + (torch.as_tensor(projected, dtype=x.dtype) - target.detach())
                x = torch.where(free[:, None], target, x)
                loss = loss + energy(x)[0] / (4 * baseline)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
            history.append(float(loss.detach()))
        means.append(float(np.mean(history)))
        print(f"epoch {epoch + 1:02d} normalized energy {means[-1]:.6f}", flush=True)

    params = np.concatenate([p.detach().numpy().ravel() for p in network.parameters()])
    export(params, destination, dict(seed=seed, epochs=epochs, examples=count, unroll=4,
                                     loss="energy_only", mean_loss_by_epoch=means, torch=torch.__version__,
                                     numpy=np.__version__, protocol_sha256=digest(protocol)))
    print(json.dumps(dict(destination=str(destination), parameters=len(params))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--examples", type=int, default=45)
    parser.add_argument("--seed", type=int, default=74291)
    args = parser.parse_args()
    train(args.epochs, args.examples, args.seed, MODEL)


if __name__ == "__main__":
    main()
