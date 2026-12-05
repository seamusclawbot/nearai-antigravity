"""Optional NEAR AI E2EE v4 transport adapter backed by nearai-inference-sdk>=0.4.0.

This module is strictly optional so core nearai_agy.py remains Python 3.9+
stdlib-only. Install with:

    pip install 'nearai-antigravity[e2ee]'   # requires Python 3.12+
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Dict, Iterator, Optional, Tuple


_INSTALL_HINT = (
    "E2EE v4 requires optional package 'nearai-inference-sdk>=0.4.0' (Python 3.12+).\n"
    "  Install with: pip install 'nearai-antigravity[e2ee]'  (or: pip install 'nearai-inference-sdk>=0.4.0')"
)

E2EE_SUPPORTED_SUFFIXES = (
    "/chat/completions",
    "/responses",
    "/embeddings",
    "/rerank",
    "/score",
    "/images/generations",
)

MAX_E2EE_SSE_SECONDS = 600.0


def is_e2ee_available() -> bool:
    """Return True if nearai-inference-sdk and httpx are importable."""
    try:
        import httpx  # noqa: F401
        import nearai_inference_sdk  # noqa: F401
        return True
    except ImportError:
        return False


def e2ee_sdk_version() -> str:
    """Return installed nearai-inference-sdk version string, or empty string."""
    try:
        import importlib.metadata
        return importlib.metadata.version("nearai-inference-sdk")
    except Exception:
        return ""


def supports_e2ee_path(url: str) -> bool:
    """Return True if the upstream URL path is an E2EE-capable inference endpoint."""
    clean = url.split("?", 1)[0].rstrip("/")
    return any(clean.endswith(sfx) for sfx in E2EE_SUPPORTED_SUFFIXES)


class E2EEUnavailableError(RuntimeError):
    """Raised when E2EE is requested without nearai-inference-sdk installed."""


class E2EETransport:
    """Thread-safe synchronous bridge over nearai_inference_sdk.InferenceClient.

    Owns a dedicated daemon asyncio event-loop thread so GatewayProxy (threaded
    HTTPServer) and cmd_pro_exec (sync CLI) can transparently send E2EE v4
    requests and stream decrypted SSE responses without ever blocking the
    asyncio event loop.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        e2ee_version: int = 4,
        signing_algo: str = "ed25519",
        timeout: float = 120.0,
    ):
        if not is_e2ee_available():
            raise E2EEUnavailableError(_INSTALL_HINT)
        if e2ee_version not in (3, 4):
            raise ValueError("e2ee_version must be 3 or 4, got: %r" % (e2ee_version,))
        self.base_url = base_url.rstrip("/")
        self.e2ee_version = int(e2ee_version)
        self.signing_algo = signing_algo
        self.timeout = float(timeout)

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="nearai-e2ee-loop",
            daemon=True,
        )
        self._thread.start()
        self._client = None
        self._http = None
        self._closed = False
        try:
            self._init_client(api_key)
        except BaseException:
            self.close()
            raise

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _init_client(self, api_key: str) -> None:
        async def _create():
            from nearai_inference_sdk import InferenceClient
            client = InferenceClient(
                api_key=api_key,
                base_url=self.base_url,
                e2ee=True,
                e2ee_version=self.e2ee_version,
                signing_algo=self.signing_algo,
            )
            return client, client.http_client

        fut = asyncio.run_coroutine_threadsafe(_create(), self._loop)
        self._client, self._http = fut.result(timeout=30.0)

    def send(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, str, Iterator[bytes]]:
        """Send an HTTP request through InferenceClient(e2ee=True).

        Returns (status_code, content_type, chunk_iterator).
        Callers should close the returned generator (e.g. via try/finally: chunks.close())
        on early exit so the underlying asyncio task and upstream stream cancel cleanly.
        """
        if self._closed:
            raise RuntimeError("E2EETransport is closed")

        req_timeout = float(timeout if timeout is not None else self.timeout)
        req_headers = {
            k: v
            for k, v in (headers or {}).items()
            if k.lower() not in ("authorization", "host")
        }

        async def _start_stream():
            import httpx
            chunk_q: asyncio.Queue = asyncio.Queue(maxsize=64)
            meta_fut: asyncio.Future = self._loop.create_future()

            async def _drive():
                resp = None
                try:
                    req = httpx.Request(
                        method=method,
                        url=url,
                        headers=req_headers,
                        content=body if body is not None else b"",
                    )
                    resp = await asyncio.wait_for(self._client.send(req), timeout=req_timeout)
                    ct = resp.headers.get("content-type") or "application/json"
                    if not meta_fut.done():
                        meta_fut.set_result((int(resp.status_code), ct))

                    if "text/event-stream" in ct.lower():
                        sse_deadline = time.monotonic() + MAX_E2EE_SSE_SECONDS
                        ait = resp.aiter_bytes().__aiter__()
                        while True:
                            rem = sse_deadline - time.monotonic()
                            if rem <= 0:
                                break
                            try:
                                chunk = await asyncio.wait_for(
                                    ait.__anext__(), timeout=min(req_timeout, rem)
                                )
                            except StopAsyncIteration:
                                break
                            if chunk:
                                await chunk_q.put((bytes(chunk), None))
                    else:
                        data = await asyncio.wait_for(resp.aread(), timeout=req_timeout)
                        if data:
                            await chunk_q.put((bytes(data), None))
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    if not meta_fut.done():
                        meta_fut.set_exception(exc)
                    else:
                        try:
                            await chunk_q.put((None, exc))
                        except Exception:
                            pass
                finally:
                    if resp is not None:
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                    try:
                        chunk_q.put_nowait((None, None))
                    except asyncio.QueueFull:
                        pass

            task = self._loop.create_task(_drive())
            status_code, content_type = await meta_fut
            return status_code, content_type, chunk_q, task

        start_fut = asyncio.run_coroutine_threadsafe(_start_stream(), self._loop)
        status_code, content_type, chunk_q, task = start_fut.result(timeout=req_timeout + 5.0)

        def _iter_chunks() -> Iterator[bytes]:
            try:
                while True:
                    get_fut = asyncio.run_coroutine_threadsafe(chunk_q.get(), self._loop)
                    data, exc = get_fut.result(timeout=req_timeout + 5.0)
                    if exc is not None:
                        raise exc
                    if data is None:
                        break
                    yield data
            finally:
                if not self._closed and not self._loop.is_closed():
                    try:
                        self._loop.call_soon_threadsafe(task.cancel)
                    except RuntimeError:
                        pass

        return status_code, content_type, _iter_chunks()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            async def _shutdown():
                current = asyncio.current_task()
                pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                if self._http is not None:
                    try:
                        await self._http.aclose()
                    except Exception:
                        pass
                if self._client is not None:
                    try:
                        await self._client.aclose()
                    except Exception:
                        pass

            if not self._loop.is_closed() and self._thread.is_alive():
                fut = asyncio.run_coroutine_threadsafe(_shutdown(), self._loop)
                fut.result(timeout=10.0)
        except Exception:
            pass
        try:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
            if not self._thread.is_alive() and not self._loop.is_closed():
                self._loop.close()
        except Exception:
            pass

    def __enter__(self) -> "E2EETransport":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
