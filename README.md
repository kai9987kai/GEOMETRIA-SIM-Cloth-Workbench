# SONAPSE–SUPERMIX FORGE

FORGE is an offline cloth simulation workbench for Windows. Open a moving cape, wind-driven flag, or cloth panel, then drag one mesh vertex in both solver views with a shared input. Record the result and bake either view to a fixed-topology Unity mesh cache.

The trained model, benchmark evidence, and release archive are published on [Hugging Face](https://huggingface.co/Kai9987kai/GEOMETRIA-SIM-Cloth-Workbench).

## Launch the workbench

Use Python 3.12 or newer. These commands install NumPy once and start the CPU workbench. The local service, bundled scenes, trained weights, and browser renderer work offline after setup.

```powershell
python -m pip install -r requirements.txt
python -m forge.server
```

Open [the local workbench](http://127.0.0.1:8840/). It opens the cape with adaptive XPBD and the experimental learned float solver. Click **Play** and grab the lower cloth, or drag while paused to advance with the pointer. The same vertex index and world-space target go to both solvers. Use the replay slider to inspect recorded states. Stepping from an earlier frame starts a new branch. Material edits apply on reset. **Bake Unity cache** exports the entire recorded branch from one view. **Export run** includes both solvers, recorded inputs, timing, solver decisions, pack and model receipts, and failures.

The inspector shows geometric stretch, penetration into the vertex contact skin, and the projected implicit-energy residual. For XPBD, the inspector reports that same energy residual for comparison, while adaptive stopping uses maximum per-iteration vertex displacement. Rendering and HTTP are excluded from the step timer.

## Native and WebGPU runtimes

The base workbench runs with NumPy inference. Install a C99-capable GCC or Clang to enable the native selectors. The build command also recognizes an MSYS2 UCRT64 GCC installed under `C:\msys64`. Use a compiler whose target matches **Python's** architecture. On the tested ARM Surface-class machine, Python and the DLL were x64 under Windows emulation.

```powershell
python -m forge build-native
python -m forge.server --webgpu
```

To use WebGPU, first run `python -m pip install -r requirements-webgpu.txt`. Restart the local server after building or changing weights. If there is no supported adapter, omit `--webgpu`. FORGE reports the startup failure and offers CPU solvers. WebGPU runs only the float network, with CPU features, collision checks, integration, and state. Its measured inference includes upload, dispatch, synchronization, and readback.

## Bake and play in Unity

```powershell
python -m forge bake --scene cape --steps 60 --output build/cape.forge.json
python -m forge verify-bake build/cape.forge.json
python -m forge replay path/to/forge-run.json
```

The bundled sample has 61 frames, 234 vertices, 408 triangles and a 2.42 m width at frame zero. Open the `unity` folder in Unity Hub with a Unity 2022.3 editor. Open `Assets/Forge/CapePreview.unity` and press **Play**. To import a new cache, use **FORGE → Import Mesh Cache**, then **FORGE → Verify Selected Cache** and **FORGE → Create Playback Object**. The importer checks frame count, indices, finite positions, timestamps, the frame-zero orientation marker and width. The player mirrors Z, reverses triangle winding, and interpolates vertex positions between recorded timestamps. One unit is one metre.

The Python round-trip and reference metadata are verified. This workstation has no Unity Editor installation, so the supplied scene and editor-side playback still need a Unity run. The importer's automated editor check can be run with `-batchmode -projectPath unity -executeMethod Forge.ForgeImporter.VerifyBundled -quit -logFile forge-unity.log`.

## Train and benchmark

PyTorch is used only for training. Install a CPU build of PyTorch 2.11.0 for the pinned training environment. On the tested x64 Python setup:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m forge.train --epochs 16 --examples 45 --seed 74291
python -m forge build-native
python -m unittest discover -s tests -v
python -m forge.benchmark --webgpu --output evidence/reproduction
```

The train command rewrites the exported weights and manifest. Close the workbench before replacing loaded native code on Windows. The benchmark without `--webgpu` runs A through F and records G as skipped. Use `--quick` only for smoke testing. The full run uses the frozen [holdout manifest](evidence/protocol.json), two deterministic run orders, 72 steps per scene, two mesh families held out from training, two held-out motion profiles, and a deliberately out-of-range cape. It writes [benchmark.json](evidence/benchmark.json) and [RESULTS.md](evidence/RESULTS.md); the reproduction command writes a separate copy.

Use the conventional adaptive solver for interactive work. It had the fastest aggregate median on the tested Surface Pro. Fixed XPBD had the lowest aggregate p95 in the final run. Learned backends remain experimental. The numerical reference itself stops short in several scenes, so the holdout cannot establish matched quality across the whole suite. See the [results](evidence/RESULTS.md) for each failed run and the individual decision gates.

The Chrome workflow receipt and rendered cape comparison are in [output/playwright](output/playwright). With the server running, the optional browser test uses the Playwright CLI and writes its downloads to that directory.

```powershell
New-Item -ItemType Directory -Force output/playwright | Out-Null
npx --yes --package @playwright/cli playwright-cli -s=forge open http://127.0.0.1:8840
npx --yes --package @playwright/cli playwright-cli -s=forge run-code --filename tests/browser-check.js
```

## Physics and runtime format

The implicit objective is

```text
E(x) = Σᵢ mᵢ ||xᵢ − yᵢ||² / (2Δt²) + Σₑ kₑ (||xᵢ − xⱼ|| − ℓₑ)² / 2
```

The predicted state `y` includes gravity, procedural wind, damped previous velocity and optional soft drag. Mass is triangle-area lumped and normalized to mean one. Damping multiplies previous velocity by `(1−damping)^(substep_dt/base_dt)`. Mesh edges act as stretching and shear springs. Two-grid-step springs at 6.5% stiffness approximate bending. Inertia and spring energies have analytical gradients. Pins have prescribed motion and zero free gradient. Contact is an external geometric projection, excluded from the differentiated objective.

The conventional implicit step uses a spring-diagonal preconditioner. The learned step multiplies it by a per-vertex MLP prediction in `[0.25, 2.5]`. Both search the same descending weights against fixed Armijo, finite-state, and swept contact checks. One check tests the physical segment from the previous state with linearly translating sphere centres. A second implicit check tests the line between optimizer iterates with colliders held at the end pose. A rejected learned proposal goes to the conventional step. Invalid solves retry with two then four substeps. The committed state stays at the previous frame when all attempts fail. A CPU step can also accept an explicit time budget via the Python API; the deterministic workbench and benchmark use iteration limits.

Training uses a four-step unroll on seeded procedural states, an energy-only normalized loss, detached local features and a straight-through projection gradient. Training states use slash meshes, sine motion, low resolutions, stiffness 1,400–4,500, and motion speed 0.5–1.8. The holdout uses alternating and centre-split topology and sweep/pulse motion. No supervised warm start or learned budget controller is included.

The portable C99 network accepts dynamic feature and hidden widths. The model-specific float network fixes the layout and embeds the pinned model in generated C99 code. Packed paths unpack signed weights inside each dot product, with four little-endian float32 scales per model. Physics stays float64. The [model manifest](models/manifest.json) contains the feature layout, version, counts, checksums, scale overhead and training receipt. The workbench reserves feature and output buffers before stepping. NumPy physics still allocates transient arrays, and the WebGPU wrapper still issues a readback per proposal.

Scene settings live in checksummed, indexed JSON packs with a bounded LRU. The workbench warms its three small presets and loads a bundled panel when a pack is damaged. The storage experiment compares retained scene meshes, on-demand geometry reconstruction, and synchronous lookahead during the inter-scene idle slot. Absolute disk paging and large-asset memory-mapping remain untested. Storage timings and solver timings appear in separate report sections.

Sweeps cover cloth vertices against a floor plane and translating spheres. Triangle-interior collisions, cloth self-collision, friction, tearing and arbitrary rig collision geometry remain outside the supported model. The 600-step workbench recording limit caps in-memory replay length. See [upstream review](UPSTREAM.md) for scope, licences and source revisions.
