"""FORGE command line tools."""
import argparse
import json
from pathlib import Path

from .bake import validate
from .model import Model, build
from .scenes import Packs, ROOT, Settings
from .session import Session


def bake(scene, steps, solver, output):
    settings, receipt = Packs().load(scene)
    model = Model() if solver not in ("adaptive", "fixed", "implicit") else None
    session = Session(settings, [solver], model, receipt)
    for frame in range(steps):
        result = session.advance(None)
        if "failure" in result:
            raise RuntimeError(f"Simulation failed at frame {frame + 1}: {result['failure']}")
    clip = session.bake(0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(clip, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    return validate(clip)


def replay(report):
    if report["schema"] != "forge-session-v1":
        raise ValueError("Unsupported run manifest")
    settings = Settings(**report["settings"])
    receipt = report["pack"]
    resolved, actual = Packs().load(receipt["requested"])
    if any(receipt[key] != actual[key] for key in ("file", "sha256")) or resolved.scene != settings.scene:
        raise ValueError("The local scene pack differs from the recorded pack")
    names = [row["name"] for row in report["solvers"]]
    model = None
    if report["model"] is not None:
        model = Model()
        if model.manifest["artifacts"] != report["model"]["artifacts"]:
            raise ValueError("The local model differs from the recorded model")
        if "webgpu" in names:
            from .gpu import WebGPU
            model.gpu = WebGPU(model.arrays["float"][0])
    replayed = Session(settings, names, model, actual)
    if [s.iterations for s in replayed.sims] != [r["iterations"] for r in report["solvers"]]:
        raise ValueError("Solver budgets differ from the recording")
    for index, row in enumerate(report["frames"][1:], 1):
        got = replayed.advance(row["drag"])
        if "failure" in got or any(a["decisions"] != b.get("decisions", a["decisions"])
                                   or a["stop"] != b["stop"] for a, b in zip(got["metrics"], row["metrics"])):
            raise ValueError(f"Replay first diverged at frame {index}")
    if "final_position_sha256" in report and replayed.report()["final_position_sha256"] != report["final_position_sha256"]:
        raise ValueError("Final pose checksum differs from the recording")
    return dict(frames=len(replayed.timeline), solvers=names,
                final_position_sha256=replayed.report()["final_position_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    native = commands.add_parser("build-native")
    native.add_argument("--cc")
    sample = commands.add_parser("bake")
    sample.add_argument("--scene", choices=("panel", "cape", "flag"), default="cape")
    sample.add_argument("--steps", type=int, choices=range(1, 601), metavar="1–600", default=60)
    sample.add_argument("--solver", choices=("fixed", "adaptive", "implicit", "learned", "specialized", "int8", "int4"),
                        default="adaptive")
    sample.add_argument("--output", type=Path, default=ROOT / "build/cape.forge.json")
    commands.add_parser("verify-bake").add_argument("file", type=Path)
    commands.add_parser("replay").add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "build-native":
        print(build(args.cc))
        return
    if args.action == "bake":
        result = bake(args.scene, args.steps, args.solver, args.output)
    else:
        data = json.loads(args.file.read_bytes())
        result = validate(data) if args.action == "verify-bake" else replay(data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
