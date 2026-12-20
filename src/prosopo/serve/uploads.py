"""Upload hardening shared by the REST API: body-size limits, in-memory multipart parsing and
safe image decoding.

Same approach as the classroom demo (``prosopo.demo.app``): bodies over the limit are rejected
from ``Content-Length`` before any parsing, and Starlette's multipart spool threshold is raised
above the limit so accepted uploads stay in memory. In addition, :class:`BodySizeLimit` counts
the bytes actually received, so a chunked request (no ``Content-Length``) or a client that
under-declares its length is cut off at the limit instead of being spooled.
"""

from __future__ import annotations

import contextlib
import io
import json
import warnings
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image
from starlette.formparsers import MultiPartParser

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def keep_multipart_in_memory(max_body: int) -> None:
    """Raise Starlette's spool threshold (process-wide) so file parts up to ``max_body`` bytes
    are kept in memory instead of a temporary file. Only ever increases it."""
    MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, max_body)


class _BodyTooLargeError(Exception):
    pass


class BodySizeLimit:
    """ASGI middleware: answer 413 to request bodies larger than ``max_body`` bytes.

    Checks ``Content-Length`` up front (a malformed value is also 413) and caps the streamed
    body, so nothing beyond ``max_body`` bytes is ever read, parsed or spooled.
    """

    def __init__(self, app: ASGIApp, max_body: int) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name == b"content-length" and (not value.isdigit() or int(value) > self.max_body):
                await self._reject(send)
                return
        received = 0
        exceeded = False
        started = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    exceeded = True
                    raise _BodyTooLargeError
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if exceeded:
                return  # the app's error response (if any) is replaced by our 413
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        with contextlib.suppress(_BodyTooLargeError):
            await self.app(scope, limited_receive, guarded_send)
        if exceeded and not started:
            await self._reject(send)

    def _limit_text(self) -> str:
        mb = self.max_body / (1024 * 1024)
        return f"{mb:.0f} MB" if mb >= 1 else f"{self.max_body} bytes"

    async def _reject(self, send: Send) -> None:
        body = json.dumps({"detail": f"Request body too large (limit {self._limit_text()})"})
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"cache-control", b"no-store"),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body.encode()})


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the image header without decoding the pixels, or ``None`` if the
    format is not recognised. Raises 413 for Pillow's decompression-bomb error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                return int(im.width), int(im.height)
    except Image.DecompressionBombError as e:
        raise HTTPException(413, "Image has too many pixels") from e
    except Exception:
        return None


def decode_image(data: bytes, max_bytes: int, max_pixels: int) -> np.ndarray:
    """Decode an uploaded image (BGR uint8) in memory, with HTTP errors for bad input:
    413 over ``max_bytes`` or ``max_pixels``, 400 for empty or undecodable data.

    The pixel count is read from the header *before* decoding, so a small file that expands to
    a huge bitmap (a "decompression bomb") is rejected without allocating it. Formats Pillow
    cannot identify are rejected as undecodable rather than handed to OpenCV unchecked.
    """
    if len(data) > max_bytes:
        raise HTTPException(413, f"Image larger than {max_bytes // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "Empty upload")
    size = image_size(data)
    if size is None:
        raise HTTPException(400, "Could not decode image")
    w, h = size
    if w * h > max_pixels:
        raise HTTPException(413, f"Image has too many pixels ({w}x{h}; limit {max_pixels})")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image")
    return img


def downscale(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Shrink so the longer side is at most ``max_side``; returns (image, scale <= 1)."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return image, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale
