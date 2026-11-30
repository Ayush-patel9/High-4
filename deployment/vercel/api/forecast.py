"""Vercel HTTP entry point for the High-4 forecast service."""

import ctypes
import json
import logging
import platform
import sys
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if sys.platform == "linux" and platform.machine() == "x86_64":
    ctypes.CDLL(str(ROOT / "runtime/libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)
from live_forecast import ForecastInputError, ForecastService, MAX_REQUEST_BYTES


@lru_cache(maxsize=1)
def service():
    return ForecastService()


class handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            service()
        except Exception:
            logging.exception("Cannot load the released forecast models")
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ready": False})
        else:
            self.send_json(HTTPStatus.OK, {"ready": True})

    def do_POST(self):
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
            data = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError, RecursionError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "The forecast inputs could not be read."})
            return
        try:
            result = service().forecast(data)
        except ForecastInputError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception:
            logging.exception("Live forecast failed")
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "The forecast service could not run."})
        else:
            self.send_json(HTTPStatus.OK, result)
