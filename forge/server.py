"""Run the offline GEOMETRIA workbench at http://127.0.0.1:8840."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import mimetypes
import secrets
from urllib.parse import urlparse

from .gpu import WebGPU
from .model import Model
from .physics import SOLVERS
from .scenes import ROOT, Packs
from .session import Session


class Workbench(HTTPServer):
    def __init__(self, address, enable_gpu=False):
        super().__init__(address, Handler)
        self.packs = Packs(capacity=3)
        # Tiny presets are resident by default. Invalid files fall back to the panel.
        for scene in ("panel", "flag", "cape"):
            self.packs.load(scene)
        self.sessions = OrderedDict()
        self.model = None
        self.model_notice = None
        self.solvers = list(SOLVERS[:3])
        try:
            self.model = Model()
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.model_notice = str(error)
            try:
                self.model = Model(library=None)
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if self.model is not None:
            self.solvers.append("learned")
            if self.model.lib is not None:
                self.solvers.extend(SOLVERS[4:7])
            if enable_gpu:
                try:
                    self.model.gpu = WebGPU(self.model.arrays["float"][0])
                    self.solvers.append("webgpu")
                except Exception as error:
                    self.model_notice = f"WebGPU unavailable: {error}"

    def new_session(self, body):
        names = body["solvers"]
        if not isinstance(names, list) or not 1 <= len(names) <= 2 or any(name not in self.solvers for name in names):
            raise ValueError("Select one or two available solvers")
        overrides = body.get("settings", {})
        if not isinstance(overrides, dict) or not set(overrides) <= {"stiffness", "damping", "speed", "rows", "cols"}:
            raise ValueError("Unsupported scene overrides")
        settings, receipt = self.packs.load(body["scene"], overrides)
        sid = secrets.token_hex(12)
        session = Session(settings, names, self.model, receipt)
        previous = body.get("previous")
        if previous in self.sessions:
            del self.sessions[previous]
        self.sessions[sid] = session
        while len(self.sessions) > 5:
            self.sessions.popitem(last=False)
        return session.frame(topology=True) | dict(id=sid)


class Handler(BaseHTTPRequestHandler):
    STATIC = {
        "/": "web/index.html", "/style.css": "web/style.css", "/app.js": "web/app.js",
        "/benchmark.json": "evidence/benchmark.json", "/results.md": "evidence/RESULTS.md",
    }

    def log_message(self, format, *args):
        if args and str(args[0]).startswith(("GET /api/", "POST /api/")):
            return
        super().log_message(format, *args)

    def send_data(self, code, data, kind="application/json", filename=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def respond(self, data, code=200, filename=None):
        self.send_data(code, json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), filename=filename)

    def local(self):
        host = self.headers.get("Host", "").split(":")[0]
        origin = self.headers.get("Origin")
        if host not in ("127.0.0.1", "localhost") or (origin and urlparse(origin).netloc != self.headers.get("Host")):
            self.respond(dict(error="This service accepts loopback workbench requests"), 403)
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        route = urlparse(self.path).path
        if route == "/favicon.ico":
            self.send_data(204, b"", "image/x-icon")
            return
        if route == "/api/config":
            server = self.server
            self.respond(dict(solvers=server.solvers, model_notice=server.model_notice,
                              native=server.model is not None and server.model.lib is not None,
                              benchmark=(ROOT / self.STATIC["/benchmark.json"]).is_file()))
            return
        filename = self.STATIC.get(route)
        if filename is None or not (ROOT / filename).is_file():
            self.respond(dict(error="File unavailable"), 404)
            return
        kind = {"js": "text/javascript", "md": "text/plain"}.get(filename.split(".")[-1],
                                                               mimetypes.guess_type(filename)[0])
        self.send_data(200, (ROOT / filename).read_bytes(), kind or "application/octet-stream")

    def do_POST(self):
        if not self.local():
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Unexpected request size")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            route = urlparse(self.path).path
            if route == "/api/session":
                result = self.server.new_session(body)
            else:
                sid = body["id"]
                if sid not in self.server.sessions:
                    self.respond(dict(error="Session expired. Reset the scene."), 404)
                    return
                self.server.sessions.move_to_end(sid)
                session = self.server.sessions[sid]
                if route == "/api/step":
                    result = session.advance(body.get("drag"))
                elif route == "/api/seek":
                    result = session.seek(body["frame"])
                elif route == "/api/report":
                    self.respond(session.report(), filename="forge-run.json")
                    return
                elif route == "/api/bake":
                    self.respond(session.bake(body["view"]), filename="cloth.forge.json")
                    return
                else:
                    self.respond(dict(error="Unknown endpoint"), 404)
                    return
            self.respond(result)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            self.respond(dict(error=str(error)), 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8840)
    parser.add_argument("--webgpu", action="store_true")
    args = parser.parse_args()
    with Workbench(("127.0.0.1", args.port), args.webgpu) as server:
        print(f"FORGE is listening at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
