"""Who can reach the two HTTP servers, and which files they may index.

Shared by backend/server.py and rag_system/api_server.py. Neither server has a
login, so the defaults keep them private to this machine:

- they listen on 127.0.0.1 (LOCALGPT_BACKEND_HOST, LOCALGPT_RAG_HOST);
- web pages other than the frontend are refused (LOCALGPT_ALLOWED_ORIGINS);
- only uploaded files can be indexed over HTTP (LOCALGPT_UPLOAD_DIR).
"""

import http.server
import logging
import os
from pathlib import Path
from typing import Any, List, Set

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"

# How much of a refused request's body to read before answering.
MAX_DISCARDED_BYTES = 64 * 1024


class UploadRejected(ValueError):
    """A path that must not be indexed. The message is safe to send to the client."""


def _setting(name: str, default: str) -> str:
    """Read an environment variable, treating an empty value as unset.

    Docker Compose passes unset variables on as empty strings, and an empty
    listen address would mean every network interface.
    """
    return os.environ.get(name, "").strip() or default


def listen_host(variable: str) -> str:
    """The address a server listens on: loopback unless `variable` says otherwise."""
    return _setting(variable, "127.0.0.1")


def upload_dir() -> Path:
    """The folder that uploads are stored in, with symlinks resolved.

    Relative to the repository rather than the working directory, so that both
    servers agree on it wherever they were started from.
    """
    folder = Path(_setting("LOCALGPT_UPLOAD_DIR", "shared_uploads")).expanduser()
    return (REPO_ROOT / folder).resolve()


def validate_index_file_paths(file_paths: List[Any]) -> List[str]:
    """Return the real paths of uploaded files, or raise UploadRejected.

    `resolve()` follows symlinks and "..", so what is compared with the upload
    folder is the file that would be opened. Index the returned paths, not the
    ones that were passed in.
    """
    root = upload_dir()
    validated = []
    for candidate in file_paths:
        try:
            path = Path(candidate).resolve()
        except (TypeError, ValueError, OSError, RuntimeError):
            raise UploadRejected("Every entry in 'file_paths' must be a file path.") from None
        # Checked before the file is looked at, so that the answer does not
        # reveal which files exist elsewhere on the machine.
        if not path.is_relative_to(root):
            raise UploadRejected(
                "Only files in the upload folder can be indexed. Upload the file first."
            )
        if not os.path.isfile(path):  # unlike path.is_file(), never raises
            raise UploadRejected(f"Uploaded file not found: {path.name}")
        validated.append(str(path))
    return validated


def allowed_origins() -> Set[str]:
    """Origins whose pages may call the servers."""
    origins = _setting("LOCALGPT_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",")
    return {origin.strip().rstrip("/").lower() for origin in origins if origin.strip()}


class GuardedRequestHandler(http.server.BaseHTTPRequestHandler):
    """Request handler that refuses calls from web pages other than the frontend.

    CORS headers only stop a page from reading the answer; the request itself
    is still carried out. So requests with a foreign Origin are turned away here,
    before any do_*() method runs. Clients that send no Origin (curl, health
    checks, the backend calling the RAG API) are not affected.

    Subclasses provide send_json_response().
    """

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        origin = self.headers.get("Origin")
        if origin is None or origin in allowed_origins():
            return True

        logger.warning(
            "Refused %s %r from origin %r. If this is your frontend, add it to "
            "LOCALGPT_ALLOWED_ORIGINS.", self.command, self.path, origin,
        )
        self._discard_body()
        self.send_json_response({"error": "This origin is not allowed."}, status_code=403)
        return False

    def send_cors_origin(self) -> None:
        """Send the CORS header that lets the frontend, and nobody else, read the answer."""
        self.send_header("Vary", "Origin")
        origin = self.headers.get("Origin")
        if origin in allowed_origins():
            self.send_header("Access-Control-Allow-Origin", origin)

    def _discard_body(self) -> None:
        """Read a small body, so the client gets the answer and not a connection reset."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if 0 < length <= MAX_DISCARDED_BYTES:
            self.rfile.read(length)
