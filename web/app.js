"use strict";

const $ = id => document.getElementById(id);
const names = {
  fixed: "Fixed XPBD", adaptive: "Adaptive XPBD", implicit: "Conventional implicit",
  learned: "Learned · Portable float", specialized: "Learned · Specialised float",
  int8: "Learned · Packed INT8", int4: "Learned · Packed INT4", webgpu: "Learned · WebGPU float",
};
const scenes = {
  panel: "Pinned panel over two moving spheres.",
  flag: "Wind-driven cloth on a fixed pole.",
  cape: "Shoulder-pinned cloth on a moving rig.",
};
const palette = [[226, 153, 93], [105, 193, 167]];
const canvases = [$("canvas-a"), $("canvas-b")];
const projected = [[], []];
let topology, frame, session, isPlaying = false, running = false, active = true;
let scene = "cape", applied = {}, drag = null, orbit = null;
let yaw = -.42, pitch = .25, pendingSeek = null, busy = false;
let available = [], benchmark = false;

function say(message, error = false) {
  if ($("status").textContent !== message) $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

async function post(route, body) {
  const response = await fetch("/api/" + route, {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "Workbench request failed");
  return data;
}

function option(value, label) { return new Option(label ?? names[value], value); }
function solverList() { return [$("solver-a").value, $("solver-b").value].filter(Boolean); }
function repaint() { if (frame) canvases.forEach((canvas, index) => draw(canvas, index)); }
function settings() {
  return Object.fromEntries(["stiffness", "damping", "speed"].map(key => [key, +$(key).value]));
}
function sliderLabels() {
  $("stiffness-value").textContent = (+$("stiffness").value).toLocaleString();
  $("damping-value").textContent = (+$("damping").value * 100).toFixed(1) + "%";
  $("speed-value").textContent = (+$("speed").value).toFixed(1) + "×";
}
function controls() {
  $("play").textContent = isPlaying ? "Ⅱ Pause" : "▶ Play";
  $("play").disabled = busy || !frame;
  $("step").disabled = busy || isPlaying || !frame;
  $("reset").disabled = busy || !frame;
  $("bake").disabled = busy || !frame || frame.last === 0;
  $("report").disabled = busy || !frame;
  $("apply").disabled = busy || Object.keys(applied).every(key => settings()[key] === applied[key]);
  $("timeline").disabled = busy || !frame || frame.last === 0;
  document.querySelectorAll(".scene-picker button, .controls select").forEach(element => {
    element.disabled = busy;
  });
}

async function restart(nextScene, overrides = {}) {
  if (busy) return;
  isPlaying = false;
  busy = true;
  pendingSeek = null;
  drag = null;
  controls();
  await waitForRequest();
  try {
    const next = await post("session", {scene: nextScene, solvers: solverList(), settings: overrides, previous: session});
    topology = next;
    session = next.id;
    scene = nextScene;
    $("scene-detail").textContent = scenes[next.settings.scene];
    $("scene-title").textContent = next.settings.scene[0].toUpperCase() + next.settings.scene.slice(1);
    $("mesh-count").textContent = next.positions[0].length + " vertices / " + next.triangles.length + " triangles";
    document.querySelectorAll("[data-scene]").forEach(button => {
      button.classList.toggle("selected", button.dataset.scene === nextScene);
      button.setAttribute("aria-pressed", String(button.dataset.scene === nextScene));
    });
    applied = Object.fromEntries(Object.keys(settings()).map(key => [key, next.settings[key]]));
    Object.entries(applied).forEach(([key, value]) => { $(key).value = value; });
    sliderLabels();
    $("view-b").hidden = next.positions.length < 2;
    solverList().forEach((solver, i) => { $(i ? "label-b" : "label-a").textContent = names[solver]; });
    pitch = next.settings.scene === "panel" ? .61 : .25;
    show(next);
    if (next.receipt.fallback) say("Scene pack unavailable. Showing bundled panel.", true);
  } catch (error) {
    say(error.message, true);
  } finally {
    busy = false;
    controls();
  }
}

function waitForRequest() {
  return new Promise(resolve => {
    const check = () => { if (running) setTimeout(check, 8); else resolve(); };
    check();
  });
}

function metric(value, factor, unit, digits = 2) {
  return value == null ? "—" : (value * factor).toFixed(digits) + unit;
}
function show(data) {
  frame = data;
  const metrics = data.failure ?? data.metrics;
  const a = metrics[0], b = metrics[1];
  $("timecode").textContent = data.time.toFixed(3) + " s";
  $("timeline").max = data.last;
  $("timeline").value = data.index;
  $("timeline").setAttribute("aria-valuetext", "Frame " + data.index + " of " + data.last);
  [a, b].forEach((row, i) => {
    $(i ? "view-time-b" : "view-time-a").textContent = row ? row.ms.toFixed(2) + " ms step" : "";
  });
  const properties = {stretch: [100, "%"], penetration: [1000, " mm"], residual: [1000, " mm"]};
  Object.keys(properties).forEach(name => {
    $("metric-" + name).textContent = metric(a?.[name], ...properties[name]);
    $("compare-" + name).textContent = b ? "B  " + metric(b[name], ...properties[name]) : "";
  });
  $("metric-delta").textContent = data.positions.length === 2 ? metric(data.delta_rms, 1000, " mm") : "—";
  $("stage-details").replaceChildren(...metrics.map((row, i) => {
    const card = document.createElement("article");
    const rows = row ? [names[solverList()[i]], row.stop.replaceAll("_", " "),
      row.iterations + " iterations · " + (row.contacts ?? "—") + " contacts",
      row.rejected + " rejected · " + row.fallback + " fallbacks",
      ...Object.entries(row.stages).map(([stage, ms]) => stage + "  " + ms.toFixed(3) + " ms"),
      ...row.retries] : ["No step recorded."];
    for (const value of rows) {
      const line = document.createElement("p");
      line.textContent = value;
      card.append(line);
    }
    return card;
  }));
  if (data.failure) {
    isPlaying = false;
    const failures = data.failure.filter(row => row.stop === "failed").flatMap(row => row.retries);
    say("Step failed · " + [...new Set(failures)].join(", ").replaceAll("_", " "), true);
  } else {
    const detail = isPlaying ? "Running" : data.index < data.last ? "Replay" : "Paused";
    say(detail + " · frame " + data.index + " / " + data.last);
  }
  repaint();
  controls();
}

async function stepOnce() {
  if (running || busy || !session) return;
  running = true;
  try {
    show(await post("step", {id: session, drag: drag?.target ? [drag.vertex, drag.target] : null}));
    if (frame.last >= 600) {
      isPlaying = false;
      say("Recording full · 600 steps");
    }
  } catch (error) {
    isPlaying = false;
    say(error.message, true);
  } finally {
    running = false;
    controls();
    if (pendingSeek != null) void seek();
  }
}

async function seek() {
  if (running || busy || pendingSeek == null) return;
  const target = pendingSeek;
  pendingSeek = null;
  running = true;
  try { show(await post("seek", {id: session, frame: target})); }
  catch (error) { say(error.message, true); }
  finally {
    running = false;
    if (pendingSeek != null) void seek();
  }
}

function camera(canvas) {
  const box = canvas.getBoundingClientRect();
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const right = [cy, 0, sy], up = [sy * sp, cp, -cy * sp], forward = [-sy * cp, sp, cy * cp];
  const scale = Math.min(box.width / 4.34, box.height / 4.16);
  return {box, right, up, forward, scale, center: [box.width * .5, box.height * .53]};
}
function dot(a, b) { return a.reduce((sum, x, i) => sum + x * b[i], 0); }
function subtract(a, b) { return a.map((x, i) => x - b[i]); }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function project(point, cam) {
  const p = [point[0], point[1] - 1.52, point[2]];
  return [cam.center[0] + dot(p, cam.right) * cam.scale,
    cam.center[1] - dot(p, cam.up) * cam.scale, dot(p, cam.forward)];
}
function draw(canvas, index) {
  const points = frame.positions[index];
  if (!points) return;
  const cam = camera(canvas);
  const {width, height} = cam.box;
  if (!width || !height) return;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(width * ratio), h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const background = ctx.createLinearGradient(0, 0, 0, height);
  background.addColorStop(0, "#18231d"); background.addColorStop(1, "#101513");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);

  function line(a, b, color, strokeWidth = 1) {
    ctx.strokeStyle = color; ctx.lineWidth = strokeWidth;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  function fillTriangle(a, b, c, color) {
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.closePath();
    ctx.fillStyle = color; ctx.fill();
    ctx.strokeStyle = color; ctx.lineWidth = .6; ctx.stroke();
  }
  for (let i = -20; i <= 20; i++) {
    const step = i * .35, color = i === 0 ? "#3c5348" : "#29382f";
    line(project([step, 0, -7], cam), project([step, 0, 7], cam), color, .7);
    line(project([-7, 0, step], cam), project([7, 0, step], cam), color, .7);
  }
  if (topology.settings.scene === "flag") {
    line(project([-1.675, 0, 0], cam), project([-1.675, 3.27, 0], cam), "#718078", 4);
  }
  const pp = points.map(p => project(p, cam));
  projected[index] = pp;
  const strains = new Float32Array(points.length);
  if ($("strain").checked) topology.edges.forEach(([a, b], k) => {
    const relative = Math.abs(Math.hypot(...subtract(points[a], points[b])) / topology.rest[k] - 1);
    strains[a] = Math.max(strains[a], relative); strains[b] = Math.max(strains[b], relative);
  });
  const render = topology.triangles.map(([a, b, c]) => ({a, b, c, depth: (pp[a][2] + pp[b][2] + pp[c][2]) / 3}));
  for (const sphere of frame.spheres) {
    const p = project(sphere, cam), ground = project([sphere[0], 0, sphere[2]], cam);
    const radius = sphere[3] * cam.scale;
    ctx.fillStyle = "#070c0aa8"; ctx.beginPath();
    ctx.ellipse(ground[0], ground[1], radius * .93, radius * .32, 0, 0, 2 * Math.PI);
    ctx.fill();
    render.push({sphere, p, radius, depth: p[2]});
  }
  const light = [-.41, .76, -.51], color = palette[index];
  render.sort((a, b) => b.depth - a.depth).forEach(item => {
    if (item.sphere) {
      const {p, radius} = item;
      const gradient = ctx.createRadialGradient(p[0] - radius * .34, p[1] - radius * .4, 0, p[0], p[1], radius);
      gradient.addColorStop(0, "#72877e"); gradient.addColorStop(.48, "#465b51"); gradient.addColorStop(1, "#26362f");
      ctx.fillStyle = gradient;
      ctx.beginPath(); ctx.arc(p[0], p[1], radius, 0, Math.PI * 2); ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = "#81988c66"; ctx.stroke();
      ctx.beginPath(); ctx.ellipse(p[0], p[1], radius, radius * .32, -.19, 0, Math.PI * 2);
      ctx.strokeStyle = "#a5baaa40"; ctx.stroke();
      return;
    }
    const {a, b, c} = item;
    const normal = cross(subtract(points[b], points[a]), subtract(points[c], points[a]));
    const lighting = .53 + .47 * Math.abs(dot(normal, light) / Math.max(1e-10, Math.hypot(...normal)));
    const strain = Math.min(1, Math.max(strains[a], strains[b], strains[c]) * 8);
    const fabric = $("strain").checked ? [92 + 163 * strain, 181 - 108 * strain, 160 - 79 * strain] : color;
    fillTriangle(pp[a], pp[b], pp[c], "rgb(" + fabric.map(s => Math.round(s * lighting)).join(",") + ")");
    if ($("mesh").checked) {
      const edge = index ? "#d9ffed46" : "#ffe5bc53";
      line(pp[a], pp[b], edge, .54); line(pp[b], pp[c], edge, .54); line(pp[c], pp[a], edge, .54);
    }
  });
  function marker(point, fill, radius) {
    ctx.beginPath(); ctx.arc(point[0], point[1], radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = "#162019"; ctx.lineWidth = .9; ctx.stroke();
  }
  topology.pins.forEach(i => marker(pp[i], "#f5e4c4", 2.4));
  if ($("contact").checked) points.forEach((p, i) => {
    if (p[1] < .026 || frame.spheres.some(s => Math.hypot(...subtract(p, s)) < s[3] + .007))
      marker(pp[i], "#ffaf87", 2.3);
  });
  if (drag) marker(pp[drag.vertex], "#fff3bd", 4.2);
}

canvases.forEach((canvas, index) => {
  canvas.addEventListener("contextmenu", event => event.preventDefault());
  canvas.addEventListener("pointerdown", event => {
    if (!frame || busy || !frame.positions[index]) return;
    if (event.button === 2 || event.shiftKey) {
      orbit = {canvas, id: event.pointerId, x: event.clientX, y: event.clientY};
    } else if (event.button === 0) {
      const cam = camera(canvas), x = event.clientX - cam.box.left, y = event.clientY - cam.box.top;
      let best = 26 ** 2, vertex = -1;
      const pins = new Set(topology.pins);
      projected[index].forEach((point, i) => {
        const distance = (point[0] - x)**2 + (point[1] - y)**2;
        if (!pins.has(i) && distance < best) { best = distance; vertex = i; }
      });
      if (vertex < 0) return;
      drag = {vertex, canvas, id: event.pointerId, x: event.clientX, y: event.clientY,
        anchor: frame.positions[index][vertex], target: null};
    } else return;
    canvas.setPointerCapture(event.pointerId);
    repaint();
  });
  canvas.addEventListener("pointermove", event => {
    if (orbit?.canvas === canvas && orbit.id === event.pointerId) {
      yaw -= (event.clientX - orbit.x) * .012;
      pitch = Math.max(.06, Math.min(1.22, pitch + (event.clientY - orbit.y) * .009));
      orbit.x = event.clientX; orbit.y = event.clientY;
      repaint();
    } else if (drag?.canvas === canvas && drag.id === event.pointerId) {
      const cam = camera(canvas);
      const dx = (event.clientX - drag.x) / cam.scale, dy = (drag.y - event.clientY) / cam.scale;
      drag.target = drag.anchor.map((v, axis) => v + dx * cam.right[axis] + dy * cam.up[axis]);
      if (!isPlaying) void stepOnce();
    }
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(type, event => {
      if (drag?.id === event.pointerId) drag = null;
      if (orbit?.id === event.pointerId) orbit = null;
      repaint();
    });
  }
});

function download(data, filename) {
  const anchor = document.createElement("a");
  anchor.download = filename;
  anchor.href = URL.createObjectURL(new Blob([JSON.stringify(data)], {type: "application/json"}));
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
}

$("play").onclick = () => {
  isPlaying = !isPlaying;
  controls();
  if (!isPlaying) say("Paused · frame " + frame.index + " / " + frame.last);
};
$("step").onclick = () => void stepOnce();
$("reset").onclick = () => void restart(scene, applied);
$("apply").onclick = () => void restart(scene, settings());
$("timeline").oninput = () => {
  isPlaying = false; pendingSeek = +$("timeline").value; controls(); void seek();
};
for (const input of ["mesh", "strain", "contact"]) $(input).onchange = repaint;
for (const input of ["stiffness", "damping", "speed"]) $(input).oninput = () => { sliderLabels(); controls(); };
for (const solver of ["solver-a", "solver-b"]) $(solver).onchange = () => void restart(scene, applied);
document.querySelectorAll("[data-scene]").forEach(button => {
  button.onclick = () => { if (button.dataset.scene !== scene) void restart(button.dataset.scene); };
});
$("orbit-left").onclick = () => { yaw -= .31; repaint(); };
$("orbit-right").onclick = () => { yaw += .31; repaint(); };
$("camera-reset").onclick = () => { yaw = -.42; pitch = scene === "panel" ? .61 : .25; repaint(); };
$("report").onclick = async () => {
  try { download(await post("report", {id: session}), "forge-run.json"); }
  catch (error) { say(error.message, true); }
};
$("bake").onclick = () => {
  isPlaying = false;
  controls();
  $("bake-view").replaceChildren(...solverList().map((s, i) => option(i, names[s])));
  $("bake-summary").textContent = (frame.last + 1) + " frames · " + frame.positions[0].length +
    " vertices · " + Math.round(1 / topology.settings.dt) + " FPS";
  $("bake-dialog").showModal();
};
$("download").onclick = async event => {
  event.preventDefault();
  try {
    const clip = await post("bake", {id: session, view: +$("bake-view").value});
    download(clip, scene + ".forge.json");
    $("bake-dialog").close();
    say("Baked " + clip.frameCount + " frames · " + clip.vertexCount + " vertices");
  } catch (error) { $("bake-summary").textContent = error.message; }
};
new ResizeObserver(repaint).observe($("views"));
let lastDraw = 0;
function loop(now) {
  if (isPlaying && !running && active && now - lastDraw >= 1000 / 60) {
    lastDraw = now;
    void stepOnce();
  }
  requestAnimationFrame(loop);
}
document.addEventListener("visibilitychange", () => { active = !document.hidden; });
async function init() {
  controls();
  try {
    const config = await (await fetch("/api/config")).json();
    available = config.solvers;
    benchmark = config.benchmark;
    $("benchmark").hidden = !benchmark;
    $("solver-a").replaceChildren(...available.map(s => option(s)));
    $("solver-b").replaceChildren(option("", "Single view"), ...available.map(s => option(s)));
    $("solver-a").value = "adaptive";
    $("solver-b").value = available.includes("learned") ? "learned" : "implicit";
    await restart(scene);
    if (config.model_notice) say(config.model_notice, true);
  } catch (error) { say(error.message, true); }
  requestAnimationFrame(loop);
}
void init();
