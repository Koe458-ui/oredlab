from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from ored.data.training_data import prompt_for
from ored.evaluation.lm_evaluator import load_language_model
from ored.inference.generator import generate_text
from ored.inference.predictor import DEFAULT_CHECKPOINT
from ored.utils.logging_utils import get_logger, section

logger = get_logger(__name__)

MAX_BODY_BYTES = 64 * 1024


class ChatModel:
    def __init__(self, checkpoint: str | Path, device: str) -> None:
        model, self.tokenizer, cfg, info = load_language_model(checkpoint, device)
        self.model = model.eval().requires_grad_(False)
        self.block_size = cfg.data.block_size
        self.device = info["device"]
        self.version = cfg.run_name

    @torch.inference_mode()
    def reply(
        self, prompt: str, max_new_tokens: int = 160, temperature: float = 0.8
    ) -> str:
        written = generate_text(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt_for(prompt),
            max_new_tokens=max_new_tokens,
            block_size=self.block_size,
            device=self.device,
            temperature=temperature,
            continuation_only=True,
        )
        return written.strip()


class OredHandler(BaseHTTPRequestHandler):
    chat: ChatModel
    api_key: str = ""
    lock = threading.Lock()
    protocol_version = "HTTP/1.1"
    rate_limit: RateLimit | None = None
    client_rate_limit: ClientRateLimit | None = None
    request_deadline = 15.0

    def handle(self) -> None:
        self._request_timer = threading.Timer(
            self.request_deadline, self._expire_request
        )
        self._request_timer.daemon = True
        self._request_timer.start()
        try:
            self.close_connection = True
            self.handle_one_request()
        finally:
            self._request_timer.cancel()

    def _expire_request(self) -> None:
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def setup(self) -> None:
        self.request.settimeout(15)
        super().setup()

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        self.close_connection = True
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        if not self.api_key:
            return True
        values = self.headers.get_all("authorization", [])
        if len(values) != 1:
            return False
        header = values[0]
        return hmac.compare_digest(
            header.encode("utf-8"), ("Bearer " + self.api_key).encode("utf-8")
        )

    def _route(self) -> str | None:
        if not self.path.startswith("/") or self.path.startswith("//"):
            return None
        try:
            return urlsplit(self.path).path.rstrip("/")
        except ValueError:
            return None

    def handle_expect_100(self) -> bool:
        self._send({"error": "Expectation not supported"}, 417)
        return False

    def do_GET(self) -> None:
        if self._route() != "/health":
            return self._send({"error": "Not found"}, 404)
        self._send({"ok": True, "mode": "inference"})

    def do_POST(self) -> None:
        if self._route() not in ("", "/chat"):
            return self._send({"error": "Not found"}, 404)
        if not self._authorised():
            return self._send({"error": "Unauthorised"}, 401)

        if (
            self.headers.get("transfer-encoding")
            or len(self.headers.get_all("content-length", [])) != 1
        ):
            return self._send({"error": "Bad request framing"}, 400)
        if self.headers.get_content_type() != "application/json":
            return self._send({"error": "Expected application/json"}, 415)
        self.connection.settimeout(15)
        value = self.headers.get("content-length") or ""
        if not value.isascii() or not value.isdecimal() or len(value) > 10:
            return self._send({"error": "Bad request"}, 400)
        if self.headers.get("content-encoding", "identity").lower() != "identity":
            return self._send({"error": "Unsupported content encoding"}, 415)
        length = int(value)

        if length <= 0 or length > MAX_BODY_BYTES:
            return self._send({"error": "Bad request"}, 400)

        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                return self._send({"error": "Incomplete request"}, 400)
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, TimeoutError, OSError, RecursionError):
            return self._send({"error": "Bad request"}, 400)

        if not isinstance(body, dict) or not isinstance(body.get("message"), str):
            return self._send({"error": "message must be a string"}, 400)
        message = body["message"].strip()
        if len(message) > 10000 or any(0xD800 <= ord(c) <= 0xDFFF for c in message):
            return self._send({"error": "Invalid message"}, 400)
        if not message:
            return self._send({"error": "Empty message"}, 400)

        self._request_timer.cancel()
        if not self.lock.acquire(blocking=False):
            return self._send({"error": "Server busy"}, 503)
        try:
            if self.client_rate_limit is not None and not self.client_rate_limit.allow(
                self.client_address[0]
            ):
                return self._send({"error": "Client rate limit exceeded"}, 429)
            if self.rate_limit is not None and not self.rate_limit.allow():
                return self._send({"error": "Rate limit exceeded"}, 429)
            reply = self.chat.reply(message)
        except Exception:
            logger.exception("Chat inference failed")
            return self._send({"error": "Inference failed"}, 500)
        finally:
            self.lock.release()
        self._send({"reply": reply, "model_version": self.chat.version})


class RateLimit:
    def __init__(self, capacity=60, refill_per_second=1.0):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.tokens = float(capacity)
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def allow(self):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(
                self.capacity,
                self.tokens + (now - self.updated) * self.refill_per_second,
            )
            self.updated = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True


class ClientRateLimit:
    def __init__(self, capacity=30, refill_per_second=0.5, max_clients=1024):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.max_clients = max_clients
        self.clients: dict[str, RateLimit] = {}
        self.lock = threading.Lock()

    def allow(self, peer: str) -> bool:
        with self.lock:
            now = time.monotonic()
            expiry = self.capacity / self.refill_per_second
            for key in list(self.clients):
                if now - self.clients[key].updated >= expiry:
                    del self.clients[key]
            if peer not in self.clients:
                if len(self.clients) >= self.max_clients:
                    return False
                self.clients[peer] = RateLimit(self.capacity, self.refill_per_second)
            return self.clients[peer].allow()


class BoundedHTTPServer(ThreadingHTTPServer):
    max_connections = 32

    def __init__(self, *args, **kwargs):
        self._slots = threading.BoundedSemaphore(self.max_connections)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class InsecureServerError(RuntimeError):
    pass


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_exposure(host: str, api_key: str, allow_no_key: bool) -> None:
    if api_key or allow_no_key or is_loopback(host):
        return
    raise InsecureServerError(
        f"refusing to listen on {host} without ORED_API_KEY: anyone who can reach this port could "
        f"chat with Ored. Set ORED_API_KEY (the same value as the "
        f"Worker secret), listen on 127.0.0.1, or pass --insecure-no-key to accept the risk."
    )


def build_server(
    host: str,
    port: int,
    checkpoint: str,
    device: str,
    api_key: str,
) -> ThreadingHTTPServer:
    class Handler(OredHandler):
        pass

    Handler.chat = ChatModel(checkpoint, device)
    Handler.api_key = api_key
    Handler.lock = threading.Lock()
    Handler.rate_limit = RateLimit()
    Handler.client_rate_limit = ClientRateLimit()
    return BoundedHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve Ored chat in inference mode.",
        epilog="Point ORED_API_URL at this server. ORED_API_KEY is read from the environment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--insecure-no-key",
        action="store_true",
        help="allow serving on a non-loopback address without ORED_API_KEY",
    )
    args = parser.parse_args(argv)

    api_key = os.environ.get("ORED_API_KEY", "")
    try:
        check_exposure(args.host, api_key, args.insecure_no_key)
    except InsecureServerError as exc:
        logger.error(str(exc))
        return 2

    server = build_server(
        host=args.host,
        port=args.port,
        checkpoint=args.checkpoint,
        device=args.device,
        api_key=api_key,
    )

    logger.info(section("ORED AI -- SERVING"))
    logger.info(f"listening on {args.host}:{args.port}")
    logger.info(f"base checkpoint : {args.checkpoint}")
    logger.info(f"api key         : {'required' if api_key else 'NOT SET'}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
