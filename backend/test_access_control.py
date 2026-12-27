#!/usr/bin/env python3
"""Which files /index may read, who can connect, and which web pages may call.

Both real HTTP handlers run on temporary loopback ports. Only the model-backed
pipeline is replaced, by a stand-in that reads the files it is handed, so a path
that should have been refused shows up here as a file that was read.

Needs only `requests` and `python-dotenv`:

    python backend/test_access_control.py
"""

import contextlib
import io
import logging
import os
import re
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND = "http://localhost:3000"
SETTINGS = (
    "LOCALGPT_ALLOWED_ORIGINS",
    "LOCALGPT_BACKEND_HOST",
    "LOCALGPT_RAG_HOST",
)


class StandInPipeline:
    """Takes the place of IndexingPipeline: reads its files, needs no models."""

    received: list = []  # every path the API handed over
    text: list = []      # the content of every file that was read

    def __init__(self, config, llm_client, ollama_config):
        self.config = config
        self.llm_client = llm_client
        self.ollama_config = ollama_config

    def run(self, file_paths):
        self.received.extend(file_paths)
        for path in file_paths:
            self.text.append(Path(path).read_text())


class StandInOllama:
    """Takes the place of the gateway's OllamaClient."""

    def is_ollama_running(self):
        return True

    def list_models(self):
        return []

    def chat_stream(self, *_args):
        return iter(["hello"])


def serve(server_class, handler):
    """Serve a handler on a free loopback port; return the server and its URL."""
    httpd = server_class(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def setUpModule():
    global WORK, UPLOADS, RAG_URL, BACKEND_URL, backend, rag_api

    temp_dir = tempfile.TemporaryDirectory(prefix="localgpt-test-")
    unittest.addModuleCleanup(temp_dir.cleanup)
    WORK = Path(temp_dir.name).resolve()
    UPLOADS = WORK / "shared_uploads"

    unittest.addModuleCleanup(os.chdir, os.getcwd())
    os.chdir(WORK)
    environment = mock.patch.dict(os.environ, {
        "DB_PATH": str(WORK / "chat_data.db"),
        "LANCEDB_PATH": str(WORK / "lancedb"),
        "LOCALGPT_UPLOAD_DIR": str(UPLOADS),
    })
    environment.start()
    unittest.addModuleCleanup(environment.stop)

    logging.disable(logging.CRITICAL)
    unittest.addModuleCleanup(logging.disable, logging.NOTSET)

    sys.path[:0] = [str(REPO_ROOT / "backend"), str(REPO_ROOT)]
    agent = mock.MagicMock()
    agent.run.return_value = {"answer": "hello", "source_documents": []}
    with contextlib.redirect_stdout(io.StringIO()), \
            mock.patch("rag_system.factory.get_agent", return_value=agent), \
            mock.patch("rag_system.factory.get_indexing_pipeline",
                       return_value=StandInPipeline({}, None, {})):
        import server as backend
        from rag_system import api_server as rag_api

    # Importing the servers loads the developer's own .env file.
    for name in SETTINGS:
        os.environ.pop(name, None)

    backend.OllamaClient = StandInOllama
    backend.ChatHandler.log_message = lambda *_args: None

    rag_server, RAG_URL = serve(socketserver.TCPServer, rag_api.AdvancedRagApiHandler)
    backend_server, BACKEND_URL = serve(backend.ReusableTCPServer, backend.ChatHandler)
    backend.RAG_API_URL = RAG_URL
    for httpd in (rag_server, backend_server):
        unittest.addModuleCleanup(httpd.server_close)
        unittest.addModuleCleanup(httpd.shutdown)


class IndexedFilesTest(unittest.TestCase):
    """POST /index only reads files that are in the upload folder."""

    def setUp(self):
        StandInPipeline.received.clear()
        StandInPipeline.text.clear()
        folder = tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(folder.cleanup)
        # A parent folder of its own, so that nothing leaks between tests.
        self.parent = Path(folder.name)
        self.uploads = self.parent / "shared_uploads"
        self.uploads.mkdir()
        settings = mock.patch.dict(os.environ, {"LOCALGPT_UPLOAD_DIR": str(self.uploads)})
        settings.start()
        self.addCleanup(settings.stop)

        self.upload = self.uploads / "notes.txt"
        self.upload.write_text("uploaded notes")
        self.secret = self.parent / "secret.txt"
        self.secret.write_text("not uploaded")

    def index(self, *file_paths):
        return requests.post(f"{RAG_URL}/index", json={"file_paths": file_paths}, timeout=10)

    def assert_refused(self, *file_paths):
        response = self.index(*file_paths)
        self.assertEqual(StandInPipeline.text, [], "a file was read")
        self.assertEqual(StandInPipeline.received, [], "the pipeline was started")
        self.assertEqual(response.status_code, 400, response.text)
        return response

    def test_uploaded_file_is_indexed(self):
        response = self.index(str(self.upload))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(StandInPipeline.text, ["uploaded notes"])

    def test_path_outside_the_upload_folder(self):
        self.assert_refused(str(self.secret))

    def test_dot_dot(self):
        self.assert_refused(f"{self.uploads}/../secret.txt")
        self.assert_refused(os.path.relpath(self.uploads) + "/../secret.txt")
        self.assert_refused(f"{self.uploads}/missing/../../secret.txt")

    def test_symlink_that_leads_out(self):
        link = self.uploads / "link.txt"
        link.symlink_to(self.secret)
        self.assert_refused(str(link))

    def test_linked_folder_that_leads_out(self):
        link = self.uploads / "folder"
        link.symlink_to(self.parent, target_is_directory=True)
        self.assert_refused(str(link / "secret.txt"))

    def test_folder_with_a_similar_name(self):
        sibling = self.parent / "shared_uploads_private"
        sibling.mkdir()
        (sibling / "secret.txt").write_text("not uploaded")
        self.assert_refused(str(sibling / "secret.txt"))

    def test_url(self):
        self.assert_refused("http://127.0.0.1:9/page.html")

    def test_one_bad_path_refuses_the_whole_request(self):
        self.assert_refused(str(self.upload), str(self.secret))

    def test_values_that_are_not_a_file_path(self):
        for value in (None, 7, "", "nul\0byte", ["notes.txt"], {"path": "notes.txt"},
                      str(self.uploads), str(self.uploads / "missing.txt"),
                      str(self.uploads / ("x" * 300))):
            with self.subTest(value=value):
                self.assert_refused(value)

    def test_answer_does_not_tell_whether_an_outside_file_exists(self):
        existing = self.assert_refused(str(self.secret))
        missing = self.assert_refused(str(self.parent / "missing.txt"))
        self.assertEqual(existing.text, missing.text)

    def test_upload_folder_may_itself_be_a_link(self):
        link = self.parent / "linked_uploads"
        link.symlink_to(self.uploads, target_is_directory=True)
        with mock.patch.dict(os.environ, {"LOCALGPT_UPLOAD_DIR": str(link)}):
            response = self.index(str(link / "notes.txt"))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(StandInPipeline.text, ["uploaded notes"])


class UploadTest(unittest.TestCase):
    """What the frontend does: upload through the gateway, then index."""

    def setUp(self):
        StandInPipeline.received.clear()
        StandInPipeline.text.clear()

    def post(self, path, **kwargs):
        response = requests.post(f"{BACKEND_URL}{path}", timeout=10, **kwargs)
        self.assertLess(response.status_code, 300, response.text)
        return response.json()

    def upload_to(self, path):
        document = ("../report.txt", b"quarterly numbers")
        stored = self.post(path, files={"files": document})["uploaded_files"][0]["stored_path"]
        self.assertEqual(Path(stored).parent, UPLOADS)

    def test_upload_to_an_index_and_build_it(self):
        index_id = self.post("/indexes", json={"name": "Reports"})["index_id"]
        self.upload_to(f"/indexes/{index_id}/upload")
        self.post(f"/indexes/{index_id}/build", json={"enableEnrich": False})
        self.assertEqual(StandInPipeline.text, ["quarterly numbers"])

    def test_upload_to_a_session_and_index_it(self):
        session_id = self.post("/sessions", json={"title": "Reports"})["session"]["id"]
        self.upload_to(f"/sessions/{session_id}/upload")
        self.post(f"/sessions/{session_id}/index")
        self.assertEqual(StandInPipeline.text, ["quarterly numbers"])


class OriginTest(unittest.TestCase):
    """Only pages served by the frontend may call the two servers."""

    def setUp(self):
        StandInPipeline.received.clear()
        StandInPipeline.text.clear()
        self.urls = (f"{RAG_URL}/health", f"{BACKEND_URL}/sessions")

    def request(self, method, url, origin, **kwargs):
        return requests.request(method, url, headers={"Origin": origin}, timeout=10, **kwargs)

    def assert_allowed(self, method, url, origin, **kwargs):
        response = self.request(method, url, origin, **kwargs)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), origin)
        self.assertEqual(response.headers.get("Vary"), "Origin")

    def assert_refused(self, method, url, origin, **kwargs):
        response = self.request(method, url, origin, **kwargs)
        self.assertEqual(response.status_code, 403, response.text)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_frontend_is_allowed(self):
        for url in self.urls:
            for origin in (FRONTEND, "http://127.0.0.1:3000"):
                for method in ("GET", "OPTIONS"):
                    with self.subTest(url=url, origin=origin, method=method):
                        self.assert_allowed(method, url, origin)

    def test_frontend_can_read_streamed_answers(self):
        for url in (RAG_URL, BACKEND_URL):
            # The RAG API keeps the connection open after the answer, so only
            # the headers are read here.
            with self.subTest(url=url), \
                    self.request("POST", f"{url}/chat/stream", FRONTEND, stream=True,
                                 json={"query": "hi", "message": "hi"}) as response:
                self.assertEqual(response.headers["Content-Type"], "text/event-stream")
                self.assertEqual(response.headers["Access-Control-Allow-Origin"], FRONTEND)

    def test_other_pages_are_refused(self):
        for url in self.urls:
            for origin in ("https://example.com", "http://localhost:3001",
                           "http://localhost:3000.example.com", "null"):
                for method in ("GET", "OPTIONS", "DELETE"):
                    with self.subTest(url=url, origin=origin, method=method):
                        self.assert_refused(method, url, origin)

    def test_refused_requests_have_no_effect(self):
        # Browsers send these without asking first: a page needs no permission
        # to POST a form or plain text, only to read the answer.
        upload = UPLOADS / "notes.txt"
        UPLOADS.mkdir(exist_ok=True)
        upload.write_text("uploaded notes")
        self.assert_refused("POST", f"{RAG_URL}/index", "https://example.com",
                            data='{"file_paths": ["%s"]}' % upload)
        self.assertEqual(StandInPipeline.received, [])

        sessions = f"{BACKEND_URL}/sessions"
        before = requests.get(sessions, timeout=10).json()["total"]
        self.assert_refused("POST", sessions, "https://example.com", data='{"title": "x"}')
        self.assertEqual(requests.get(sessions, timeout=10).json()["total"], before)

    def test_allowed_origins_can_be_changed(self):
        origins = "http://192.168.1.20:3000/, https://Docs.example.com"
        with mock.patch.dict(os.environ, {"LOCALGPT_ALLOWED_ORIGINS": origins}):
            for url in self.urls:
                self.assert_allowed("GET", url, "http://192.168.1.20:3000")
                self.assert_allowed("GET", url, "https://docs.example.com")
                self.assert_refused("GET", url, FRONTEND)

    def test_empty_setting_means_the_default(self):
        with mock.patch.dict(os.environ, {"LOCALGPT_ALLOWED_ORIGINS": ""}):
            for url in self.urls:
                self.assert_allowed("GET", url, FRONTEND)
                self.assert_refused("GET", url, "https://example.com")


class ListenAddressTest(unittest.TestCase):
    """Both servers stay on this machine unless told otherwise."""

    def setUp(self):
        self.servers = {
            "LOCALGPT_BACKEND_HOST": backend.main,
            "LOCALGPT_RAG_HOST": rag_api.start_server,
        }

    def listen_address(self, start):
        """The host a server asks for when it starts. No port is opened."""
        asked = []
        with mock.patch.object(socketserver.TCPServer, "server_bind",
                               lambda httpd: asked.append(httpd.server_address[0])), \
                mock.patch.object(socketserver.TCPServer, "server_activate"), \
                mock.patch.object(socketserver.BaseServer, "serve_forever"), \
                contextlib.redirect_stdout(io.StringIO()):
            start()
        return asked[0]

    def test_loopback_by_default(self):
        for variable, start in self.servers.items():
            with self.subTest(variable=variable):
                self.assertEqual(self.listen_address(start), "127.0.0.1")

    def test_empty_setting_means_the_default(self):
        # An empty address would mean every network interface.
        for variable, start in self.servers.items():
            for value in ("", " "):
                with self.subTest(variable=variable, value=value), \
                        mock.patch.dict(os.environ, {variable: value}):
                    self.assertEqual(self.listen_address(start), "127.0.0.1")

    def test_network_access_is_opt_in(self):
        for variable, start in self.servers.items():
            with self.subTest(variable=variable), \
                    mock.patch.dict(os.environ, {variable: "0.0.0.0"}):
                self.assertEqual(self.listen_address(start), "0.0.0.0")


class DockerTest(unittest.TestCase):
    """Compose publishes ports on this machine only; containers reach each other."""

    def setUp(self):
        self.compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    def test_ports_are_published_on_loopback_by_default(self):
        published = re.findall(r'^\s+- "(\S*\d+:\d+)"$', self.compose, re.MULTILINE)
        self.assertEqual(len(published), 4, published)
        for mapping in published:
            with self.subTest(mapping=mapping):
                self.assertRegex(mapping, r"^\$\{LOCALGPT_\w+_HOST:-127\.0\.0\.1\}:\d+:\d+$")

    def test_servers_listen_on_the_container_network(self):
        # Loopback inside a container is unreachable from every other container.
        for variable, dockerfile in (("LOCALGPT_BACKEND_HOST", "Dockerfile.backend"),
                                     ("LOCALGPT_RAG_HOST", "Dockerfile.rag-api")):
            with self.subTest(variable=variable):
                self.assertIn(f"- {variable}=0.0.0.0\n", self.compose)
                self.assertIn(f"ENV {variable}=0.0.0.0\n",
                              (REPO_ROOT / dockerfile).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
