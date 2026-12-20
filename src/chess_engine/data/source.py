"""Byte sources for a compressed dump: a local file, or a URL read with resumption.

Both expose ``read(size)``, ``info`` (what the origin says about the file) and ``bytes_read``,
so the rest of the pipeline does not care where the bytes come from.

``HttpStream`` survives dropped connections: it reconnects with ``Range: bytes=<next>-`` and
checks the ``ETag`` (or ``Last-Modified``) is still the one of the first response, so a file that
was replaced in the meantime is an error instead of a silent splice of two files. A response that
ends before ``Content-Length`` is a cut connection, not the end of the file; the end is only
trusted when every announced byte has arrived.
"""

import http.client
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

USER_AGENT = "chess-lab-fetch/0.1"


class SourceError(RuntimeError):
    """The origin cannot be read."""


class SourceChangedError(SourceError):
    """The file changed on the server between two connections."""


@dataclass(frozen=True)
class SourceInfo:
    location: str
    etag: str | None
    last_modified: str | None
    size: int | None  # compressed size in bytes, if the origin says it


class ByteSource:
    """Common interface: context manager, ``read``, ``info`` and ``bytes_read``."""

    info: SourceInfo
    bytes_read: int

    def read(self, size: int = -1) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class FileStream(ByteSource):
    """A local file."""

    def __init__(self, path: str | Path) -> None:
        self._handle: BinaryIO
        try:
            self._handle = Path(path).open("rb")  # noqa: SIM115  (closed by close())
            size = Path(path).stat().st_size
        except OSError as error:
            raise SourceError(f"cannot read {path}: {error}") from error
        self.info = SourceInfo(str(path), None, None, size)
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self.bytes_read += len(data)
        return data

    def close(self) -> None:
        self._handle.close()


class _Retry(Exception):
    """A failure worth another connection."""


class HttpStream(ByteSource):
    """A URL read in order, reconnecting with ``Range`` when the connection drops.

    ``max_retries`` bounds the reconnections *without progress*: every byte received gives the
    budget back, so a flaky but moving connection finishes, and a dead one fails after
    ``max_retries`` waits of ``backoff``, ``2*backoff``, ... (at most ``max_wait`` seconds).
    """

    def __init__(
        self,
        url: str,
        *,
        max_retries: int = 5,
        backoff: float = 1.0,
        max_wait: float = 30.0,
        timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = url
        self._max_retries = max_retries
        self._backoff = backoff
        self._max_wait = max_wait
        self._timeout = timeout
        self._sleep = sleep
        self._response: Any = None
        self._failures = 0
        self._known = False
        self.bytes_read = 0
        self._connect()

    # -- connection -------------------------------------------------------------------------

    def _fail(self, reason: object) -> None:
        """Count a failure: wait before the next connection, or give up."""
        self._failures += 1
        if self._failures > self._max_retries:
            size = self.info.size if self._known else None
            raise SourceError(
                f"{self._url}: giving up after {self._max_retries} retries at byte "
                f"{self.bytes_read} of {size if size is not None else 'unknown'}: {reason}"
            )
        wait = min(self._backoff * 2 ** (self._failures - 1), self._max_wait)
        self._sleep(wait)

    def _connect(self) -> None:
        while True:
            try:
                self._open()
                return
            except _Retry as retry:
                self._fail(retry)

    def _open(self) -> None:
        headers = {"User-Agent": USER_AGENT}
        if self.bytes_read:
            headers["Range"] = f"bytes={self.bytes_read}-"
        request = urllib.request.Request(self._url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=self._timeout)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 429 or error.code >= 500:
                raise _Retry(f"HTTP {error.code}") from error
            raise SourceError(f"{self._url}: HTTP {error.code} {error.reason}") from error
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            raise _Retry(error) from error
        try:
            if self._known:
                self._check_same_file(response)
            else:
                length = response.headers.get("Content-Length")
                self.info = SourceInfo(
                    self._url,
                    response.headers.get("ETag"),
                    response.headers.get("Last-Modified"),
                    int(length) if length is not None and length.isdigit() else None,
                )
                self._known = True
        except SourceError:
            response.close()
            raise
        self._response = response

    def _check_same_file(self, response: Any) -> None:
        """A reconnection must continue the same file, from the byte we asked for."""
        if self.bytes_read:
            if response.status != 206:
                raise SourceError(
                    f"{self._url}: the server does not honor Range requests "
                    f"(HTTP {response.status} when resuming at byte {self.bytes_read})"
                )
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {self.bytes_read}-"):
                raise SourceError(
                    f"{self._url}: asked for bytes from {self.bytes_read}, got Content-Range "
                    f"{content_range!r}"
                )
        for name, old in (("ETag", self.info.etag), ("Last-Modified", self.info.last_modified)):
            if old is not None:
                new = response.headers.get(name)
                if new != old:
                    raise SourceChangedError(
                        f"{self._url} changed while it was being read: {name} was {old!r} and "
                        f"is now {new!r}; start again"
                    )
                return  # ETag is enough; Last-Modified is only the fallback

    # -- reading ----------------------------------------------------------------------------

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size is None or size < 0:
            chunks = []
            while chunk := self.read(1 << 20):
                chunks.append(chunk)
            return b"".join(chunks)
        while True:
            if self._response is None:
                self._connect()
            try:
                data = self._response.read(size)
            except (OSError, http.client.HTTPException) as error:
                self._drop()
                self._fail(error)
                continue
            if data:
                self.bytes_read += len(data)
                self._failures = 0
                return bytes(data)
            total = self.info.size
            if total is None or self.bytes_read >= total:
                return b""  # the real end: every announced byte arrived (or none was announced)
            self._drop()
            self._fail("the connection closed before the whole file arrived")

    def _drop(self) -> None:
        if self._response is not None:
            self._response.close()
            self._response = None

    def close(self) -> None:
        self._drop()


def open_source(location: str, **http_options: Any) -> ByteSource:
    """``HttpStream`` for an ``http(s)://`` URL, ``FileStream`` for anything else.

    ``http_options`` (``max_retries``, ``backoff``, ``max_wait``, ``timeout``, ``sleep``) only
    apply to URLs.
    """
    if location.startswith(("http://", "https://")):
        return HttpStream(location, **http_options)
    return FileStream(location)
