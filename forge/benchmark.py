"""Paired A–G matrix and pack-transition measurements."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import random
import sysconfig
from time import perf_counter
import tracemalloc

import numpy as np

from . import __version__
from .gpu import WebGPU
from .model import LIBRARY, Model
from .physics import CONTACT_TOL, RESIDUAL_TOL, Simulation
from .scenes import Mesh, Packs, ROOT, digest

CASES = (("A", "fixed"), ("B", "adaptive"), ("C", "implicit"), ("D", "learned"),
         ("E", "specialized"), ("F8", "int8"), ("F4", "int4"), ("G", "webgpu"))


def percentile(values, p):
    return float(np.percentile(values, p)) if len(values) else None


def working_set():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return info.rss, getattr(info, "peak_wset", info.rss), getattr(info, "num_page_faults", None)
    except ImportError:
        return None, None, None


def rollout(mesh, solver, model, iterations, steps, tolerance=RESIDUAL_TOL):
    sim = Simulation(mesh, solver, model, iterations, residual_tolerance=tolerance)
    rows, frames = [], []
    for _ in range(steps):
        row = sim.step()
        rows.append(row)
        if row["stop"] == "failed":
            break
        frames.append(sim.state.x)
    return rows, np.asarray(frames)


def stats(rows, positions, reference, frames):
    n = min(len(positions), len(reference))
    distance = (np.sqrt(np.mean(np.sum((positions[:n] - reference[:n])**2, axis=2), axis=1))
                if n else [])
    stops = dict(Counter(row["stop"] for row in rows))
    proposals = sum(row["proposals"] for row in rows)
    maxes = {name: max((row[name] for row in rows if row[name] is not None), default=None)
             for name in ("penetration", "stretch", "residual")}
    times = [row["ms"] for row in rows]
    return dict(median_ms=percentile(times, 50), p95_ms=percentile(times, 95), stops=stops,
                valid_frames=len(positions), requested_frames=frames, compared_frames=n,
                max=maxes, trajectory_rms_m=float(np.sqrt(np.mean(np.square(distance)))) if n else None,
                trajectory_max_rms_m=max(distance, default=None), proposals=proposals,
                rejected_rate=sum(row["rejected"] for row in rows) / max(1, proposals),
                fallback_rate=sum(row["fallback"] for row in rows) / max(1, proposals),
                retry_events=sum(len(row["retries"]) for row in rows),
                stages_ms={stage: dict(median=percentile([row["stages"][stage] for row in rows], 50),
                                       p95=percentile([row["stages"][stage] for row in rows], 95))
                           for stage in rows[0]["stages"]}, steps=rows)


def compare(left, right):
    arows, ax = left
    brows, bx = right
    size = min(len(ax), len(bx))
    keys = ("stop", "iterations", "proposals", "rejected", "fallback", "substeps", "retries", "decisions")
    return dict(frames=size, equal_lengths=len(ax) == len(bx),
                decision_rows_equal=len(arows) == len(brows) and
                all(all(a[k] == b[k] for k in keys) for a, b in zip(arows, brows)),
                max_abs_m=float(np.max(np.abs(ax[:size] - bx[:size]))) if size else None,
                rms_m=float(np.sqrt(np.mean(np.sum((ax[:size]-bx[:size])**2, axis=2)))) if size else None)


def storage(mode, trace=False):
    sequence = ["panel", "cape", "flag", "cape", "panel", "flag", "panel", "cape"]
    if trace:
        tracemalloc.start()
    start_rss, _, faults_before = working_set()
    start = perf_counter()
    packs = Packs(capacity=3 if mode == "resident" else 2)
    make = lambda name: Mesh(packs.load(name)[0])
    resident = {name: make(name) for name in ("panel", "cape", "flag")} if mode == "resident" else {}
    setup = (perf_counter() - start) * 1000
    visits = []
    prepared = None
    for index, scene in enumerate(sequence):
        begin = perf_counter()
        if mode == "resident":
            mesh = resident[scene]
        elif prepared is not None:
            mesh = prepared
            prepared = None
        else:
            mesh = make(scene)
        sim = Simulation(mesh)
        load = (perf_counter() - begin) * 1000
        first = sim.step()["ms"]
        steady = [sim.step()["ms"] for _ in range(5)]
        prepare = 0.
        # Synchronous lookahead in the inter-scene idle slot, outside sim.step.
        if mode == "prefetched" and index + 1 < len(sequence):
            begin = perf_counter()
            prepared = make(sequence[index + 1])
            prepare = (perf_counter() - begin) * 1000
        visits.append(dict(scene=scene, visible_ms=load, prefetch_ms=prepare, first_step_ms=first,
                           frame_spike_ms=first - float(np.median(steady))))
    peak = None
    if trace:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    end_rss, _, faults_after = working_set()
    return dict(mode=mode, visits=visits, setup_ms=setup, first_load_ms=visits[0]["visible_ms"],
                warm_p95_ms=percentile([r["visible_ms"] for i, r in enumerate(visits)
                                        if r["scene"] in sequence[:i]], 95),
                peak_traced_bytes=peak if trace else storage(mode, True)["peak_traced_bytes"],
                start_rss=start_rss, end_rss=end_rss, bytes_read=packs.bytes_read,
                process_page_faults=None if faults_after is None else faults_after - faults_before)


def hardware():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return dict(platform=platform.platform(), system_architecture=platform.machine(),
                python_architecture=sysconfig.get_platform(), cpu=cpu, threads=os.cpu_count(),
                python=platform.python_version(), numpy=np.__version__, forge=__version__)


def run(protocol, gpu, output, quick=False):
    raw = protocol.read_bytes()
    document = json.loads(raw)
    if document["version"] != 1 or document["residual_m"] != RESIDUAL_TOL or document["contact_m"] != CONTACT_TOL:
        raise ValueError("Incompatible benchmark protocol")
    model = Model()
    if model.lib is None:
        raise ValueError("Build the native runtime before benchmarking")
    unavailable = None
    if gpu:
        try:
            model.gpu = WebGPU(model.arrays["float"][0])
            model.gpu.predict(np.zeros((4, 6), dtype=np.float32), np.zeros(4, dtype=np.float32))
        except Exception as error:
            model.gpu = None
            unavailable = f"{type(error).__name__}: {error}"
    else:
        unavailable = "WebGPU was disabled for this run"
    seed = np.random.default_rng(903)
    x = (seed.random((1024, 6)) * np.array([2.5, 3., 3., 2., 1., 1.])).astype(np.float32)
    actual = np.empty(len(x), dtype=np.float32)
    expected = model.reference(x)
    fixture_step = seed.normal(0, .015, (len(x), 3))
    parity = {}
    for label, s in CASES[3:]:
        if label == "G" and unavailable:
            continue
        error = model.predict(x, s, actual) - expected
        parity[s] = dict(max_scale=float(np.max(np.abs(error))),
                         max_delta_m=float(np.max(np.abs(error[:, None] * fixture_step))))
    steps = 12 if quick else document["steps"]
    repeats = 1 if quick else document["repetitions"]
    packs = Packs()
    results = []
    for case in document["cases"]:
        settings, receipt = packs.load(case["scene"], {key: value for key, value in case.items() if key != "id"})
        mesh = Mesh(settings)
        ref_rows, ref = rollout(mesh, "implicit", None, document["reference_iterations"], steps,
                                document["reference_residual_m"])
        entry = dict(id=case["id"], settings=vars(settings), pack=receipt, vertices=len(mesh.x0),
                     triangles=len(mesh.triangles), runs=[], parity=[])
        entry["reference"] = stats(ref_rows, ref, ref, steps)
        for repeat in range(repeats):
            work = list(CASES)
            random.Random(174 + repeat).shuffle(work)
            runs = {}
            for label, solver in work:
                if label == "G" and unavailable:
                    continue
                iterations = document["xpbd_iterations" if label in ("A", "B") else "implicit_iterations"]
                rollout(mesh, solver, model, iterations, 2)
                rows, frames = runs[label] = rollout(mesh, solver, model, iterations, steps)
                entry["runs"].append(stats(rows, frames, ref, steps) | dict(label=label, solver=solver, repeat=repeat))
            rows_py, frames_py = rollout(mesh, "learned", Model(library=None),
                                         document["implicit_iterations"], steps)
            entry["parity"].append({label: compare(runs["D"], backend)
                                    for label, backend in (list(runs.items()) + [("Python", (rows_py, frames_py))])
                                    if label in ("E", "F8", "F4", "G", "Python")})
        results.append(entry)
        print(f"Finished {case['id']} ({len(mesh.x0)} vertices)", flush=True)
    out = dict(schema="forge-benchmark-v1", protocol=document, protocol_sha256=digest(raw),
               quick=quick, hardware=hardware(), matrix=dict(CASES), model=model.manifest,
               source_sha256={path.relative_to(ROOT).as_posix(): digest(path.read_bytes())
                              for directory in ("forge", "runtime")
                              for path in sorted((ROOT / directory).iterdir()) if path.is_file()},
               deployment=dict(native_bytes=LIBRARY.stat().st_size, native_sha256=digest(LIBRARY.read_bytes()),
                               compiler=json.loads((LIBRARY.parent / "native.json").read_bytes()),
                               source_app_bytes=sum(p.stat().st_size for p in deployment_files()),
                               runtime_dependencies_included=False),
               collisions=dict(supported=["vertex vs plane", "vertex vs translating sphere (linear within substep)"],
                               unsupported=["self collision", "edge/face contact", "rig mesh contact",
                                            "tearing", "friction", "rotating/non-spherical colliders"]),
               gpu=dict(adapter=None if unavailable else model.gpu.info, skipped=unavailable),
               fixture_parity=parity, process_memory_bytes=working_set()[:2], cases=results,
               storage=[storage(mode) for mode in ("resident", "ondemand", "prefetched")])
    out["summary"] = summarize(out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "RESULTS.md").write_text(markdown(out), encoding="utf-8")
    return out


def deployment_files():
    for folder in ("web", "forge", "packs", "models", "runtime"):
        yield from (p for p in (ROOT / folder).iterdir() if p.is_file())


def summarize(report):
    groups = {label: [row for case in report["cases"] for row in case["runs"] if row["label"] == label]
              for label in report["matrix"]}
    summary = {}
    for label, runs in groups.items():
        if not runs:
            continue
        rows = [sample for run in runs for sample in run["steps"]]
        summary[label] = dict(median_ms=percentile([row["ms"] for row in rows], 50),
                              p95_ms=percentile([row["ms"] for row in rows], 95),
                              requested=sum(run["requested_frames"] for run in runs),
                              valid=sum(run["valid_frames"] for run in runs),
                              converged=sum(run["stops"].get("converged", 0) for run in runs),
                              failures=sum(run["stops"].get("failed", 0) for run in runs),
                              max_penetration=max((row["penetration"] for row in rows if row["penetration"] is not None), default=None),
                              max_stretch=max((row["stretch"] for row in rows if row["stretch"] is not None), default=None),
                              mean_trajectory_rms_m=mean_available(run["trajectory_rms_m"] for run in runs),
                              median_inference_ms=percentile([row["stages"]["inference"] for row in rows], 50))
    return summary


def mean_available(values):
    measured = [value for value in values if value is not None]
    return float(np.mean(measured)) if measured else None


def markdown(report):
    entries = report["summary"]
    gain = 1 - entries["E"]["p95_ms"] / entries["D"]["p95_ms"]
    gate = report["protocol"]["runtime_p95_gain_target"]
    lines = ["# FORGE measured results", "",
             f'{report["hardware"]["cpu"]}, {report["hardware"]["platform"]}, '
             f'{report["hardware"]["python_architecture"]}.',
             f'Protocol SHA-256 `{report["protocol_sha256"]}`. '
             f'{"Quick trial" if report["quick"] else "Full holdout"}. '
             "Timings include the solver and exclude scene loading, HTTP, and rendering.", "",
             "| Run | Median ms | p95 ms | Valid/requested | Converged | Failed | Max skin breach m | Max stretch | Mean reference RMS m |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, row in entries.items():
        lines += [f'| {label} / {report["matrix"][label]} | {row["median_ms"]:.3f} | {row["p95_ms"]:.3f} | '
                  f'{row["valid"]}/{row["requested"]} | {row["converged"]} | {row["failures"]} | '
                  f'{number(row["max_penetration"])} | {number(row["max_stretch"], 4)} | '
                  f'{number(row["mean_trajectory_rms_m"])} |']
    parity = [case for entry in report["cases"] for case in entry["parity"]]
    float_pass = all(row["equal_lengths"] and row["decision_rows_equal"] and row["max_abs_m"] is not None
                     and row["max_abs_m"] <= report["protocol"]["float_rollout_atol_m"]
                     for case in parity for label, row in case.items() if label in ("E", "Python"))
    float_pass &= all(report["fixture_parity"][mode]["max_scale"] <= report["protocol"]["float_scale_atol"]
                      for mode in ("learned", "specialized"))
    lines += ["", f"Specialised float p95 reduction from portable C99: **{gain:.1%}**. "
              f"20% runtime target {'met for this sample' if gain >= gate else 'missed'}.",
              f"Float Python/C99 proposal, decision and rollout parity: **{'pass' if float_pass else 'fail'}**.",
              "Parity compares line-search weights and rejected proposals, plus stop and retry decisions.", "",
              "## Decision gates", "",
              f'- **Learning.** Portable learning converged on {entries["D"]["converged"]} frames versus '
              f'{entries["C"]["converged"]} for conventional implicit. Budget-limited frames and gaps '
              "in the independent high-budget reference prevent a full matched-quality pass.",
              "- **Storage.** Scene settings are resident in the workbench. Transition tests include geometry "
              "reconstruction, and the memory savings of the small bundled packs are modest." ]
    sizes = report["deployment"]["compiler"]["sizes"]
    lines.append(f'- **Build size.** Portable float DLL {sizes["portable-float"]:,} B. '
                 f'Portable and specialised float DLL {sizes["specialized-float"]:,} B. '
                 f'Combined DLL with INT8/INT4 {sizes["forge"]:,} B.')
    for label, precision in (("F8", "int8"), ("F4", "int4")):
        rows = [case[label] for case in parity]
        rms = max((row["rms_m"] for row in rows if row["rms_m"] is not None), default=None)
        limit = report["protocol"]["quantized_rollout_rms_m"][precision]
        passed = rms is not None and rms <= limit and all(row["equal_lengths"] for row in rows)
        lines.append(f"- **{precision.upper()}.** {'Passed' if passed else 'Failed'} the {limit:g} m "
                     f"rollout-RMS limit and equal-length gate. Worst RMS {number(rms)} m.")
    if report["gpu"]["skipped"]:
        lines.append("- **WebGPU.** " + report["gpu"]["skipped"])
    else:
        adapter = report["gpu"]["adapter"]
        lines.append(f'- **WebGPU.** {adapter["device"]} via {adapter["backend_type"]}. '
                     "Timed calls include dispatch and CPU–GPU transfers.")
    lines += ["",
              "## Scene results and limitations", ""]
    for case in report["cases"]:
        ref = case["reference"]
        report_rows = ", ".join(f'{r["label"]}/{r["repeat"]} {r["stops"]}' for r in case["runs"])
        lines += [f'- **{case["id"]}** ({case["vertices"]} vertices). Reference {ref["stops"]}. {report_rows}.']
    lines += ["", "A trajectory is compared until the first failed step in either rollout. The high-budget "
              "reference is numerical and the raw receipts retain its residual and failed steps. XPBD uses "
              "a displacement stopping rule, so its convergence count is solver-local. Stretch, skin breach "
              "and trajectory RMS use the same definitions across solvers.", "",
              "## Storage", "",
              "| Mode | First visible ms | Warm p95 ms | Peak traced bytes | Bytes read |",
              "|---|---:|---:|---:|---:|"]
    for row in report["storage"]:
        lines += [f'| {row["mode"]} | {row["first_load_ms"]:.3f} | {row["warm_p95_ms"]:.3f} | '
                  f'{row["peak_traced_bytes"]} | {row["bytes_read"]} |']
    lines += ["", "Resident startup and idle prefetch are itemized in the JSON. Traced memory covers Python "
              "allocations tracked by tracemalloc. Bytes read count requested file bytes, with no inference "
              "about physical disk I/O. Process RSS and available page faults are reported separately.", "",
              "## Release", "",
              "Adaptive XPBD is the default. Learned backends are experimental. Collision evidence covers "
              "swept cloth vertices against analytic colliders. This study makes no claim about cloth "
              "self-contact, full GPU physics, or performance at production mesh sizes.", ""]
    return "\n".join(lines)


def number(value, digits=6):
    return f"{value:.{digits}f}" if value is not None else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "evidence/protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence")
    parser.add_argument("--webgpu", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.protocol, args.webgpu, args.output, args.quick)


if __name__ == "__main__":
    main()
