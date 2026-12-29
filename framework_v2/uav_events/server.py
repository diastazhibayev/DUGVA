"""Local-only post-flight HTTP API. No arbitrary file paths are accepted over HTTP."""
from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .adapters import Projector
from .engine import map_point
from .sessions import DB, restore, png
from .store import Store

STATIC = Path(__file__).with_name("static")
PREVIEWS = STATIC.parents[1] / ".work/public_frames"
STUDIES = STATIC.parents[2] / "docs/results/public_geolocation"
STUDY_CSV = {"berlin": "errors.csv", "kim": "points.csv", "powder": "pavement.csv"}
STUDY_ASSETS = {"/public/": ("public.html", "text/html"),
                "/public/public.js": ("public.js", "text/javascript"),
                "/public/public.css": ("public.css", "text/css"),
                "/public/style.css": ("style.css", "text/css")}
ASSETS = {"/":"index.html", "/index.html":"index.html", "/app.js":"app.js",
          "/style.css":"style.css"}
FORMATS = {"csv":"text/csv","jsonl":"application/x-ndjson","geojson":"application/geo+json",
           "kml":"application/vnd.google-earth.kml+xml","markers":"application/json"}


def _number(v):
    return type(v) in (int,float) and math.isfinite(v)


def add_annotation(db, projection, data):
    if not isinstance(data,dict) or type(data.get("frame_id")) is not int:
        raise ValueError("An integer frame_id is required")
    kind, note = data.get("kind"), data.get("note","")
    if kind not in ("point","bookmark") or not isinstance(note,str) or len(note)>1000:
        raise ValueError("Invalid marker kind or note")
    frame = db.frame(data["frame_id"], include_evaluation=False)
    if frame is None:
        raise ValueError("Unknown frame")
    item = dict(frame_id=data["frame_id"], timestamp=frame["timestamp"], kind=kind, note=note,
                u=None, v=None, source="manual")
    if kind == "point":
        u, v = data.get("u"), data.get("v")
        if not (_number(u) and _number(v) and 0 <= u < projection.width and 0 <= v < projection.height):
            raise ValueError("Marker must be inside the image")
        item.update(u=u, v=v)
        item.update(projection.point(u, v, frame["uav"], frame["timestamp"]))
        map_point(item, db.meta().get("origin"))
    return db.add_marker(item)


def open_projection(folder, meta):
    if meta["mode"] == "local":
        from .local_area import local_projector
        return local_projector(folder, meta)
    return Projector(restore(folder, meta), meta["width"], meta["height"],
                     relative=meta["mode"] == "relative")


def _recordings(root, clips):
    if clips is None:
        return {None: root}
    if not isinstance(clips, dict) or not clips:
        raise ValueError("A clip catalog must be a nonempty dictionary")
    folders = {}
    databases = set()
    for key, title in clips.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid clip identifier")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("A clip needs a title")
        folder = root / key
        db = folder / DB
        if db.resolve() != db:
            raise ValueError("Each clip database must be directly inside its own directory")
        stat = db.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in databases:
            raise ValueError("Clips cannot share a database")
        databases.add(identity)
        folders[key] = folder
    return folders


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, directory, port=8765, *, clips=None):
        self.root = Path(directory).resolve()
        folders = _recordings(self.root, clips)
        self.clips = dict(clips) if clips is not None else None
        self.sessions = {}
        self._stores = ExitStack()
        try:
            for key, folder in folders.items():
                db = self._stores.enter_context(Store(folder / DB))
                meta = db.meta()
                if meta["status"] != "finished":
                    raise ValueError(f"Review requires a completed recording: {folder.name}")
                projection = open_projection(folder, meta)
                self.sessions[key] = folder, db, projection
            if self.clips is None:
                _, self.db, self.projection = self.sessions[None]
            super().__init__(("127.0.0.1", port), Request)
        except BaseException:
            self._stores.close()
            raise

    def server_close(self):
        try:
            super().server_close()
        finally:
            self._stores.close()


class Request(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def send(self, data, content="application/json", status=200, download=None, location=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode()
        self.send_response(status)
        self.send_header("Content-Type",content)
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("Cache-Control","no-store")
        if location:
            self.send_header("Location", location)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def study_route(self, path):
        """Read only the named study outputs and sampled images. No session writes."""
        if self.command != "GET":
            return self.send({"error": "Read-only study"}, status=405)
        if path in STUDY_ASSETS:
            asset, mime = STUDY_ASSETS[path]
            return self.send((STATIC / asset).read_bytes(), mime + "; charset=utf-8")
        match = re.fullmatch(r"/public/(berlin|kim|powder)/(data|results\.csv|([0-9]{1,4})\.jpg)", path)
        if match:
            name, action, number = match.groups()
            if action == "data":
                from .public_data import dataset
                return self.send(dict(dataset(name), has_flights=hasattr(self.server, "clips")))
            if action == "results.csv":
                return self.send((STUDIES / name / STUDY_CSV[name]).read_bytes(),
                                 "text/csv; charset=utf-8", download=name + "-" + STUDY_CSV[name])
            frame = int(number)
            valid = {"berlin": range(0, 8235, 100), "kim": range(1), "powder": range(600, 840)}
            image = PREVIEWS / name / f"{frame}.jpg"
            if frame in valid[name] and image.resolve().is_relative_to(PREVIEWS.resolve()):
                return self.send(image.read_bytes(), "image/jpeg")
        return self.send({"error": "Unknown public measurement"}, status=404)

    def is_page(self, path):
        return path == "/public/"

    def handle_route(self):
        host = self.headers.get("Host","")
        if host not in [f"{h}:{self.server.server_port}" for h in ("127.0.0.1","localhost")]:
            return self.send({"error":"Invalid local host"},status=403)
        path = urlsplit(self.path).path
        # A bookmark from another application can open HTML, never data.
        navigation = (self.command == "GET" and self.is_page(path) and
                      self.headers.get("Sec-Fetch-Mode") == "navigate")
        origin = self.headers.get("Origin")
        if not navigation and ((origin and origin != f"http://{host}") or
                               self.headers.get("Sec-Fetch-Site")=="cross-site"):
            return self.send({"error":"Same-origin requests only"},status=403)
        return self.route_local(urlsplit(self.path))

    def route_local(self, url):
        """Only reached after loopback host and request origin checks."""
        path = url.path
        if path.startswith("/public/"):
            return self.study_route(path)
        if isinstance(self.server, StudyServer):
            if self.command == "GET" and path == "/":
                return self.send(b"", status=302, location="/public/")
            return self.send({"error": "Not found"}, status=404)
        key = None
        clips = self.server.clips
        if clips is not None:
            if path == "/" and self.command == "GET":
                return self.send(b"", status=302, location=f"/clips/{next(iter(clips))}/")
            match = re.fullmatch(r"/clips/([A-Za-z0-9_-]+)(/.*)", path)
            if not match or match[1] not in clips:
                return self.send({"error": "Unknown clip"}, status=404)
            key, path = match.groups()
        if self.command == "GET" and path in ASSETS:
            f = STATIC/ASSETS[path]
            kind = {".js":"text/javascript",".css":"text/css",".html":"text/html"}[f.suffix]
            return self.send(f.read_bytes(),kind+"; charset=utf-8")
        return self.recording_route(key, path, url)

    def recording_route(self, key, path, url):
        clips = self.server.clips
        # Keep the selection local to this request, including writes from other tabs.
        folder, db, projection = self.server.sessions[key]
        if self.command == "POST" and path == "/api/markers":
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size <= 16384 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON marker")
            data = json.loads(self.rfile.read(size))
            return self.send(add_annotation(db, projection, data), status=201)
        if self.command == "DELETE" and (match:=re.fullmatch(r"/api/markers/(\d+)",path)):
            ok = db.delete_marker(int(match[1]))
            return self.send({"deleted":ok},status=200 if ok else 404)
        if self.command == "GET":
            if path == "/api/session":
                session = dict(meta=db.meta(), tracks=db.tracks(), frames=list(db.frames()),
                               markers=db.markers())
                if getattr(self.server, "workspace", False):
                    session["workspace_url"] = "/"
                    session["public_datasets"] = False
                else:
                    session["public_datasets"] = (STUDIES / "berlin/errors.csv").is_file()
                if clips is not None:
                    session["meta"]["title"] = clips[key]
                    session["clips"] = [dict(id=k, title=t, active=k == key) for k, t in clips.items()]
                return self.send(session)
            if path == "/api/meta":
                return self.send(dict(db.meta(), title=clips[key]) if clips is not None else db.meta())
            if path == "/api/tracks":
                return self.send(db.tracks())
            if path == "/api/markers":
                return self.send(db.markers())
            if path == "/api/find":
                q = parse_qs(url.query,strict_parsing=True)
                filters = {}
                for k, vals in q.items():
                    if len(vals)!=1:
                        raise ValueError("Duplicate filter")
                    if k in ("bounds","geo_bounds"):
                        v = tuple(map(float,vals[0].split(",")))
                        if len(v)!=4:
                            raise ValueError("Expected west,south,east,north")
                    elif k in ("start","end","min_confidence"):
                        v = float(vals[0])
                    elif k=="category":
                        v = vals[0]
                    elif k=="track_id":
                        v = int(vals[0])
                    else:
                        raise ValueError("Unknown filter")
                    filters[k] = v
                return self.send(db.find(**filters))
            if match:=re.fullmatch(r"/api/(frame|record)/(\d{1,10})",path):
                fid = int(match[2])
                row = db.frame(fid)
                if row is not None:
                    if match[1]=="record":
                        return self.send(row)
                    image = png(folder,fid).read_bytes()
                    if hashlib.sha256(image).hexdigest() != row.get("image_sha256"):
                        return self.send({"error":"Image checksum mismatch"}, status=409)
                    return self.send(image,"image/png")
            if match:=re.fullmatch(r"/api/export/([a-z]+)",path):
                fmt = match[1]
                if fmt in FORMATS:
                    name = "markers.json" if fmt=="markers" else "observations."+fmt
                    return self.send(db.export(fmt).encode(),FORMATS[fmt],download=name)
        self.send({"error":"Not found"},status=404)

    def do_GET(self):
        try:
            self.handle_route()
        except (ValueError,TypeError,OverflowError,RecursionError) as exc:
            self.send({"error":str(exc)},status=400)
        except FileNotFoundError:
            self.send({"error":"Asset unavailable"},status=404)
        except (ConnectionError, TimeoutError):
            pass

    do_POST = do_DELETE = do_GET


class StudyServer(ThreadingHTTPServer):
    """Launch only the public results without preparing the simulation catalog."""
    def __init__(self, port=0):
        super().__init__(("127.0.0.1", port), Request)


def serve(directory, port=8765, *, open_browser=False, clips=None):
    with LocalServer(directory, port, clips=clips) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
