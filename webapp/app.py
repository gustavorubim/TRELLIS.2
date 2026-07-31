from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import uuid
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
STATIC_ROOT = Path(__file__).resolve().parent / "static"
JOB_ROOT = REPO_ROOT / "outputs" / "webapp"
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
SAMPLE_FILES = {
    "robot": REPO_ROOT / "samples" / "input" / "retro_robot.png",
    "teapot": REPO_ROOT / "samples" / "input" / "blue_teapot.png",
    "mantis": REPO_ROOT / "samples" / "input" / "clockwork_mantis_green.png",
    "camper": REPO_ROOT / "samples" / "input" / "lunar_camper_green.png",
    "submarine": REPO_ROOT / "samples" / "input" / "turtle_submarine_green.png",
    "owl": REPO_ROOT / "samples" / "input" / "owl_courier_green.png",
}
DEMO_ASSETS = {
    "glb": REPO_ROOT / "outputs" / "retro_robot.glb",
    "stl": REPO_ROOT / "outputs" / "retro_robot.stl",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(serialized, encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                return
            except PermissionError as error:
                if attempt == 5:
                    print(f"Status replace locked for {path}: {error}", flush=True)
                    break
                time.sleep(0.05 * (2**attempt))

        try:
            path.write_text(serialized, encoding="utf-8")
        except PermissionError as error:
            print(f"Status persistence skipped for {path}: {error}", flush=True)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        except PermissionError:
            pass


class JobManager:
    def __init__(self, demo: bool = False) -> None:
        self.demo = demo
        self.pending: queue.Queue[str] = queue.Queue()
        self.states: dict[str, dict[str, object]] = {}
        self.lock = threading.Lock()
        self.service = None
        self.worker = threading.Thread(target=self._worker_loop, name="trellis-worker", daemon=True)
        self.worker.start()

    def create(self, data: bytes, filename: str, seed: int, steps: int) -> dict[str, object]:
        job_id = uuid.uuid4().hex
        job_dir = JOB_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        input_path = job_dir / "input_upload"
        input_path.write_bytes(data)
        state: dict[str, object] = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": "Waiting for the GPU worker",
            "filename": filename,
            "seed": seed,
            "steps": steps,
            "created_at": utc_now(),
            "updated_at": utc_now(),
        }
        with self.lock:
            self.states[job_id] = state
            write_json(job_dir / "status.json", state)
        self.pending.put(job_id)
        return state.copy()

    def get(self, job_id: str) -> dict[str, object] | None:
        with self.lock:
            state = self.states.get(job_id)
            if state is not None:
                return state.copy()
        status_path = JOB_ROOT / job_id / "status.json"
        if status_path.exists():
            return json.loads(status_path.read_text(encoding="utf-8"))
        return None

    def update(self, job_id: str, **changes: object) -> None:
        with self.lock:
            state = self.states[job_id]
            state.update(changes)
            state["updated_at"] = utc_now()
            write_json(JOB_ROOT / job_id / "status.json", state)

    def _progress(self, job_id: str, value: float, stage: str, message: str) -> None:
        self.update(
            job_id,
            status="processing",
            stage=stage,
            progress=round(float(value), 3),
            message=message,
        )

    def _process_demo(self, job_id: str) -> dict[str, object]:
        stages = [
            (0.08, "preparing", "Preparing the foreground and transparency mask"),
            (0.18, "loading", "Loading TRELLIS.2-4B into the staged CUDA pipeline"),
            (0.34, "generating", "Generating geometry and PBR material on the CUDA GPU"),
            (0.78, "exporting_glb", "Baking texture and exporting the interactive GLB"),
            (0.92, "exporting_stl", "Converting the finalized mesh to geometry-only STL"),
        ]
        for value, stage, message in stages:
            self._progress(job_id, value, stage, message)
            time.sleep(0.7)
        if not all(path.exists() for path in DEMO_ASSETS.values()):
            raise FileNotFoundError("Demo assets are missing. Generate the sample GLB and STL first.")
        job_dir = JOB_ROOT / job_id
        shutil.copy2(DEMO_ASSETS["glb"], job_dir / "model.glb")
        shutil.copy2(DEMO_ASSETS["stl"], job_dir / "model.stl")
        return {
            "glb": str(job_dir / "model.glb"),
            "stl": str(job_dir / "model.stl"),
            "export_mode": "pbr",
            "final_vertices": 156708,
            "final_faces": 149914,
            "gpu": "Demo mode using validated RTX 4070 output",
        }

    def _worker_loop(self) -> None:
        while True:
            job_id = self.pending.get()
            try:
                state = self.get(job_id)
                if state is None:
                    continue
                if self.demo:
                    result = self._process_demo(job_id)
                else:
                    if self.service is None:
                        from webapp.service import TrellisService

                        self.service = TrellisService()
                    job_dir = JOB_ROOT / job_id
                    result = self.service.process(
                        input_path=job_dir / "input_upload",
                        output_dir=job_dir,
                        seed=int(state["seed"]),
                        steps=int(state["steps"]),
                        progress=lambda value, stage, message: self._progress(
                            job_id, value, stage, message
                        ),
                    )
                self.update(
                    job_id,
                    status="complete",
                    stage="complete",
                    progress=1.0,
                    message="Ready — drag the model to orbit, then download GLB or STL",
                    glb_url=f"/api/jobs/{job_id}/model.glb",
                    stl_url=f"/api/jobs/{job_id}/model.stl",
                    result=result,
                )
            except Exception as error:
                self.update(
                    job_id,
                    status="error",
                    stage="error",
                    message=str(error),
                    error_type=type(error).__name__,
                    traceback=traceback.format_exc(),
                )
            finally:
                self.pending.task_done()


class TrellisHandler(BaseHTTPRequestHandler):
    manager: JobManager

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}", flush=True)

    def _json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, content_type: str | None = None, download: bool = False) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        mime = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="trellis-{path.name}"')
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _job_id(path: str) -> str | None:
        parts = path.strip("/").split("/")
        if len(parts) < 3 or parts[:2] != ["api", "jobs"]:
            return None
        candidate = parts[2]
        if len(candidate) != 32 or any(character not in "0123456789abcdef" for character in candidate):
            return None
        return candidate

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._file(STATIC_ROOT / "index.html", "text/html; charset=utf-8")
            return
        if path in {"/app.js", "/styles.css"}:
            self._file(STATIC_ROOT / path.removeprefix("/"))
            return
        if path == "/api/health":
            self._json({"status": "ok", "demo": self.manager.demo})
            return
        if path.startswith("/samples/"):
            sample = path.removeprefix("/samples/").removesuffix(".png")
            source = SAMPLE_FILES.get(sample)
            if source is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self._file(source, "image/png")
            return

        job_id = self._job_id(path)
        if job_id is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path == f"/api/jobs/{job_id}":
            state = self.manager.get(job_id)
            if state is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self._json(state)
            return
        if path == f"/api/jobs/{job_id}/model.glb":
            self._file(JOB_ROOT / job_id / "model.glb", "model/gltf-binary", download=False)
            return
        if path == f"/api/jobs/{job_id}/model.stl":
            self._file(JOB_ROOT / job_id / "model.stl", "model/stl", download=True)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/jobs":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._json(
                {"error": "Upload an image smaller than 24 MB."},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type not in {"image/png", "image/jpeg", "image/webp"}:
            self._json({"error": "Use a PNG, JPEG, or WebP image."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            seed = max(0, min(int(self.headers.get("X-Trellis-Seed", "42")), 2_147_483_647))
            steps = max(4, min(int(self.headers.get("X-Trellis-Steps", "8")), 20))
        except ValueError:
            self._json({"error": "Seed and steps must be integers."}, HTTPStatus.BAD_REQUEST)
            return
        filename = self.headers.get("X-Filename", "upload.png")[:160]
        state = self.manager.create(self.rfile.read(length), filename, seed, steps)
        self._json(state, HTTPStatus.ACCEPTED)


def serve(host: str, port: int, demo: bool) -> None:
    JOB_ROOT.mkdir(parents=True, exist_ok=True)
    manager = JobManager(demo=demo)
    handler = type("ConfiguredTrellisHandler", (TrellisHandler,), {"manager": manager})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    mode = "demo" if demo else "CUDA"
    print(f"TRELLIS Studio ({mode}) running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def process_once(input_path: Path, output_dir: Path, seed: int, steps: int) -> None:
    from webapp.service import TrellisService

    service = TrellisService()
    result = service.process(
        input_path,
        output_dir,
        seed,
        steps,
        lambda value, stage, message: print(
            json.dumps({"progress": value, "stage": stage, "message": message}), flush=True
        ),
    )
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Windows web app for TRELLIS.2-4B.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--demo", action="store_true", help="Use the validated sample output without CUDA inference.")
    parser.add_argument("--process-once", type=Path)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "webapp-smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.process_once:
        process_once(args.process_once, args.output_dir, args.seed, args.steps)
    else:
        serve(args.host, args.port, args.demo)


if __name__ == "__main__":
    main()
