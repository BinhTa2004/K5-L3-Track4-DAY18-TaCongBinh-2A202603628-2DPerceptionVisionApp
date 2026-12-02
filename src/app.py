"""Local-only HTTP app. No cloud APIs or uploaded image storage."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import torch
from .common import ROOT, Predictor, image_from_bytes, summarize

WEB = ROOT / "src/web"

def make_handler(predictor):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def json_response(self, value, status=200):
            payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/api/health":
                return self.json_response({"ready": True, "threshold": predictor.threshold,
                                           "model": "ShapeCNN", "classes": list(summarize([])["counts"])})
            demo_path = ROOT / "docs/demo/examples.json"
            if self.path == "/api/demo":
                data = json.loads(demo_path.read_text(encoding="utf-8")) if demo_path.exists() else []
                return self.json_response([{"name": r["name"], "url": f"/api/demo/image/{i}"}
                                           for i, r in enumerate(data)])
            if self.path.startswith("/api/demo/image/"):
                try:
                    index = int(self.path.rsplit("/", 1)[1])
                    entries = json.loads(demo_path.read_text(encoding="utf-8"))
                    if index < 0:
                        raise ValueError("index")
                    relative = entries[index]["path"]
                    path = (ROOT / relative).resolve()
                    if not path.is_relative_to(ROOT):
                        raise ValueError("path")
                    payload = path.read_bytes()
                except (ValueError, IndexError, OSError):
                    return self.json_response({"error": "Không tìm thấy ảnh."}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                return self.wfile.write(payload)
            static = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                      "/style.css": ("style.css", "text/css")}
            if self.path not in static:
                return self.json_response({"error": "Không tìm thấy đường dẫn."}, 404)
            name, mime = static[self.path]
            payload = (WEB / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path != "/api/predict":
                return self.json_response({"error": "Không tìm thấy đường dẫn."}, 404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12_000_000:
                    raise ValueError("Lô ảnh rỗng hoặc vượt giới hạn 12 MB.")
                request = json.loads(self.rfile.read(length))
                items = request.get("images", [])
                if not isinstance(items, list) or not 1 <= len(items) <= 24:
                    raise ValueError("Mỗi lượt cần từ 1 đến 24 ảnh.")
                images, names = [], []
                for item in items:
                    encoded = item["data"].split(",", 1)[-1]
                    image = image_from_bytes(base64.b64decode(encoded, validate=True))
                    images.append(image)
                    names.append(str(item.get("name", "image"))[:100])
                with lock:
                    decisions = predictor.predict(images)
                for decision, name in zip(decisions, names):
                    decision["file"] = name
                return self.json_response({"items": decisions, "threshold": predictor.threshold,
                                           **summarize(decisions)})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return self.json_response({"error": str(exc)}, 400)

    return Handler

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8018)
    args = ap.parse_args()
    torch.set_num_threads(4)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(Predictor()))
    print(f"ShapeSort: http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
