"""Serve High-4 and its live forecast form on the local computer."""

import argparse
import json
import logging
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from live_forecast import ForecastInputError, ForecastService, MAX_REQUEST_BYTES, ROOT

ASSET_FOLDERS = {"dashboard", "docs", "reports", "results"}
ROOT_FILES = {"Topic3_Retail_Stock_Planning.pdf"}


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, service, **kwargs):
        self.service = service
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status, response):
        content = json.dumps(response, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and (
            origin is None or origin == f"http://{host}"
        )

    def send_head(self):
        if not self.local_request():
            self.send_error(HTTPStatus.FORBIDDEN)
            return None
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.send_json(HTTPStatus.OK, {"ready": True})
            return None
        if path == "/api" or path.startswith("/api/"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "This forecast route was not found."})
            return None
        if path in {"/", "/dashboard", "/dashboard/"}:
            self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
            self.send_header("Location", "/dashboard/index.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        try:
            full_path = Path(self.translate_path(self.path)).resolve()
            parts = full_path.relative_to(ROOT).parts
        except (ValueError, OSError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        allowed = parts and (
            parts[0] in ASSET_FOLDERS
            or len(parts) == 1 and parts[0] in ROOT_FILES
            or parts in {("models", "final", "m5_models.zip"), ("models", "final", "favorita_models.zip")}
        )
        if not allowed or any(part.startswith(".") for part in parts) or not full_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        return super().send_head()

    def do_POST(self):
        if not self.local_request():
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "Open the dashboard on this computer."})
            return
        if urlsplit(self.path).path != "/api/forecast":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "This forecast route was not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send forecast inputs as JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_REQUEST_BYTES:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Send a sales history smaller than 128 KB."})
            return
        try:
            payload = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError, RecursionError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "The forecast inputs could not be read."})
            return
        try:
            result = self.service.forecast(payload)
        except ForecastInputError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception:
            logging.exception("Live forecast failed")
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "The forecast could not run. Check the local server."})
        else:
            self.send_json(HTTPStatus.OK, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    service = ForecastService()

    def handler(*request):
        return DashboardHandler(*request, service=service)

    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"High-4 is ready at http://127.0.0.1:{server.server_port}/dashboard/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
