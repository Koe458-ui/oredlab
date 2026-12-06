from __future__ import annotations

import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import test_security
from ored.learning.checkpoints import ObjectExistsError, digest, upload_verified
from ored.serving.server import OredHandler
from ored.utils.http import authenticated_open
from test_checkpoint_store import FakeBucket
from test_security import KEY, request


@pytest.fixture
def server():
    yield from test_security.server.__wrapped__()


def test_conflicting_checkpoint_is_never_overwritten(tmp_path):
    bucket = FakeBucket()
    source = tmp_path / "new.pt"
    source.write_bytes(b"new")
    bucket.objects["base.pt"] = b"old"
    with pytest.raises(ObjectExistsError):
        upload_verified(bucket, source, "base.pt", digest(source))
    assert bucket.objects["base.pt"] == b"old"
    assert not bucket.removed


def test_identical_checkpoint_upload_is_idempotent(tmp_path):
    bucket = FakeBucket()
    source = tmp_path / "new.pt"
    source.write_bytes(b"same")
    upload_verified(bucket, source, "base.pt", digest(source))
    upload_verified(bucket, source, "base.pt", digest(source))
    assert bucket.objects["base.pt"] == b"same"


def test_busy_inference_rejects_instead_of_queuing(server):
    with OredHandler.lock:
        assert request(server, token=KEY)[0] == 503
    assert request(server, token=KEY)[0] == 200


def test_deep_json_returns_bad_request(server):
    body = b'{"message":"hello","extra":' + b"[" * 30000 + b"0" + b"]" * 30000 + b"}"
    assert request(server, body=body, token=KEY)[0] == 400


def test_authenticated_requests_do_not_follow_redirects():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/destination")
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_port}/source",
            headers={"Authorization": "Bearer test", "apikey": "test"},
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            authenticated_open(req, timeout=2)
        assert caught.value.code == 302
        caught.value.close()
        assert received == ["/source"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_rate_limit_refills_without_tracking_untrusted_addresses(monkeypatch):
    from ored.serving import server as serving

    clock = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: clock[0])
    limit = serving.RateLimit(capacity=2)
    assert limit.allow() and limit.allow()
    assert not limit.allow()
    clock[0] = 1.0
    assert limit.allow()
    assert not limit.allow()


def test_connection_slots_are_released_after_handler_failure():
    from ored.serving.server import BoundedHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            raise ValueError("test handler failure")

    httpd = BoundedHTTPServer(("127.0.0.1", 0), Handler)
    try:
        assert httpd._slots.acquire(blocking=False)
        httpd.handle_error = lambda *args: None
        httpd.shutdown_request = lambda *args: None
        httpd.process_request_thread(None, ("127.0.0.1", 0))
        for _ in range(httpd.max_connections):
            assert httpd._slots.acquire(blocking=False)
        assert not httpd._slots.acquire(blocking=False)
    finally:
        httpd.server_close()


def test_failed_checkpoint_download_preserves_existing_file(tmp_path):
    from ored.learning.checkpoints import fetch_record
    from ored.learning.records import Checkpoint
    from ored.learning.store import StoreError

    bucket = FakeBucket()
    bucket.objects["best.pt"] = b"corrupt"
    target = tmp_path / "best.pt"
    target.write_bytes(b"known good")
    record = Checkpoint(object_path="best.pt", sha256="0" * 64, size_bytes=7)
    with pytest.raises(StoreError, match="sha256"):
        fetch_record(bucket, record, target)
    assert target.read_bytes() == b"known good"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/object",
        "https://user:pass@example.com/object",
        "file:///etc/passwd",
    ],
)
def test_credentials_require_secure_storage_transport(url):
    req = urllib.request.Request(url, headers={"apikey": "test"})
    with pytest.raises(urllib.error.URLError):
        authenticated_open(req, timeout=1)


def test_unverified_checkpoint_is_not_deserialized(tmp_path, monkeypatch):
    from ored.learning import checkpoints
    from ored.learning.records import Checkpoint

    bucket = FakeBucket()
    bucket.objects["best.pt"] = b"corrupt"
    record = Checkpoint(object_path="best.pt", sha256="0" * 64, size_bytes=7)

    def forbidden_load(*args, **kwargs):
        pytest.fail("checkpoint loaded before integrity verification")

    monkeypatch.setattr(checkpoints, "load_checkpoint", forbidden_load)
    report = checkpoints.verify_checkpoint(None, bucket, record, workdir=tmp_path)
    assert not report.ok
    assert not report.loads


def test_client_limits_are_isolated_and_bounded(monkeypatch):
    from ored.serving import server as serving

    clock = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: clock[0])
    limit = serving.ClientRateLimit(capacity=2, refill_per_second=1, max_clients=2)
    assert limit.allow("peer-a") and limit.allow("peer-a")
    assert not limit.allow("peer-a")
    assert limit.allow("peer-b")
    assert not limit.allow("peer-c")
    clock[0] = 2.0
    assert limit.allow("peer-c")


def test_request_deadline_closes_idle_connection():
    import socket

    class Handler(OredHandler):
        request_deadline = 0.15

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(httpd.server_address, timeout=2) as sock:
            sock.sendall(b"GET /health HTTP/1.1\r\n")
            assert sock.recv(1) == b""
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_unsupported_content_encoding_is_rejected(server):
    assert request(server, token=KEY, headers={"content-encoding": "gzip"})[0] == 415


def test_decompression_limit_preserves_existing_output(tmp_path):
    import gzip

    from ored.data.readers import ReaderError
    from ored.storage.raw import _decompress

    source = tmp_path / "data.gz"
    source.write_bytes(gzip.compress(b"a" * 1024))
    target = tmp_path / "data"
    target.write_bytes(b"previous")
    with pytest.raises(ReaderError, match="byte limit"):
        _decompress(source, "gzip", max_bytes=32)
    assert source.exists()
    assert target.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {source, target}


@pytest.mark.parametrize(
    "tag", ["../escape", "/absolute", "a/b", "..", "C:drive", "x."]
)
def test_learning_export_rejects_unsafe_tags(tag):
    from ored.learning.dataset import DatasetError, DatasetSpec

    with pytest.raises(DatasetError, match="invalid dataset tag"):
        DatasetSpec(tag).validate()
