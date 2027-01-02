"""dsgx10 vision encoder: DeepSeek-V4.1 1017's ViT + aligner as a small side process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}.
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply is {"ok": false, "code": "too_many_rows", "error"} and encoding stops at that image.
"""

import argparse
import base64
import hashlib
import http.client
import ipaddress
import io
import json
import os
import signal
import socket
import socketserver
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin, urlsplit, urlunsplit

import torch
from PIL import Image

MAX_PIXELS = 25_000_000  # image decompression-bomb guard
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=100)
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights resident


def _default_cache_mib():
    v = os.environ.get("VISION_CACHE_MIB")
    if v is None:
        return 2048
    try:
        return max(0, int(v))
    except ValueError:
        if v != "":
            print(f"warning: invalid VISION_CACHE_MIB={v!r}; defaulting to 2048", file=sys.stderr, flush=True)
        return 2048


p.add_argument("--cache-mib", type=int, default=_default_cache_mib())
a = p.parse_args()

sys.path.insert(0, os.path.join(a.model, "inference"))
import image_processor as ip  # noqa: E402  (the checkpoint's own code)
import vision as _vision  # noqa: E402
from vision import Aligner, ViT  # noqa: E402

# The reference calls scaled_dot_product_attention on 3D strided views ([heads, n, d] after a
# transpose), which only the MATH backend takes (42 ms per layer at 3.8k patches on GB10). The same
# function on a contiguous 4D view runs the flash kernel (0.65 ms); outputs agree to bf16 rounding.
import torch.nn.functional as _F  # noqa: E402


class _FShim:
    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *a, **kw):
        if q.dim() == 3:
            return _F.scaled_dot_product_attention(q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(),
                                                   v.unsqueeze(0).contiguous(), *a, **kw)[0]
        return _F.scaled_dot_product_attention(q, k, v, *a, **kw)


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

cfg = json.load(open(os.path.join(a.model, "inference", "config.json")))
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_model = None
_lock = threading.Lock()
_video_lock = threading.Lock()
_last = time.time()

# Bounded LRU cache of encoded image spans, keyed by the full SHA-256 of the raw image bytes.
# _cache_lock is a leaf lock: never acquire _lock inside it, and never do PIL/CUDA work under it.
_cache = OrderedDict()
_cache_bytes = 0
_cache_max_bytes = max(0, a.cache_mib) << 20
_cache_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0


def _cache_clear():
    global _cache_bytes, _cache_hits, _cache_misses
    with _cache_lock:
        _cache.clear()
        _cache_bytes = 0
        _cache_hits = 0
        _cache_misses = 0


def _cache_stats():
    with _cache_lock:
        return {"hits": _cache_hits, "misses": _cache_misses, "entries": len(_cache),
                "bytes": _cache_bytes, "max_bytes": _cache_max_bytes}


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def load():
    """ViT, aligner and the three delimiter vectors, bf16 on the GPU (the reference's dtypes)."""
    global _model
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    sd = {}
    for f in sorted({idx[k] for k in want}):
        with safe_open(os.path.join(a.model, f), framework="pt", device="cpu") as h:
            for k in want:
                if idx[k] == f:
                    sd[k] = h.get_tensor(k)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")  # as generate.py: the RoPE tables (get_vision_cos_sin) are made on it
    vit, aligner = ViT(args), Aligner(args)
    vit.load_state_dict({k[len("vision."):]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
    aligner.load_state_dict({k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
    vit.eval(), aligner.eval()
    delim = {k: sd[k].to("cuda", torch.bfloat16) for k in ("image_start", "image_newline", "image_end")}
    _model = (vit, aligner, delim)
    log(f"loaded {len(sd)} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return _model


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _is_public_ip(ip):
    """Whether an ipaddress address is globally routable and safe to fetch from (no SSRF)."""
    if not ip.is_global:
        return False
    if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved
            or ip.is_unspecified or getattr(ip, "is_site_local", False)):
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in ipaddress.IPv4Network("100.64.0.0/10"):  # CGNAT
            return False
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        for net in ("fec0::/10", "::/96", "::ffff:0:0:0/96", "64:ff9b:1::/48"):
            if ip in ipaddress.IPv6Network(net):
                return False
        if ip.ipv4_mapped is not None and not _is_public_ip(ip.ipv4_mapped):
            return False
        if ip.sixtofour is not None and not _is_public_ip(ip.sixtofour):
            return False
        if ip.teredo is not None:
            if not (_is_public_ip(ip.teredo[0]) and _is_public_ip(ip.teredo[1])):
                return False
        if ip in ipaddress.IPv6Network("64:ff9b::/96"):
            v4 = ipaddress.IPv4Address(int(ip) & 0xffffffff)
            if not _is_public_ip(v4):
                return False
        return True
    return False


def _public(host, kind="image"):
    """Only public addresses are fetched (no loopback, private, link-local or reserved: no SSRF into the
    cluster); VISION_ALLOW_PRIVATE=1 lifts it for tests. `kind` names the input in the message."""
    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return
    for _, _, _, _, sa in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(sa[0].split("%", 1)[0])
        if not _is_public_ip(ip):
            raise MediaError("%s URL host %s is not a public address" % (kind, host))


MAX_REDIRECTS = 3


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, port, connect_ip, timeout):
        super().__init__(host, port, timeout=timeout)
        self._connect_ip = connect_ip

    def connect(self):
        self.sock = socket.create_connection((self._connect_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, connect_ip, timeout, context):
        super().__init__(host, port, timeout=timeout, context=context)
        self._connect_ip = connect_ip

    def connect(self):
        sock = socket.create_connection((self._connect_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _fetch_http(url, limit, kind, deadline=None):
    """Manual HTTP(S) fetch with DNS pinning (resolve once, validate every IP, connect to the validated
    address), no proxy handlers, no ftp:// redirects, and redirect bodies never read."""
    allow_private = os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1"
    ssl_ctx = None
    cur = url
    for _ in range(MAX_REDIRECTS + 1):
        try:
            parts = urlsplit(cur)
            host = parts.hostname
            port = parts.port
        except ValueError as e:
            raise MediaError("%s URL is invalid" % kind) from e
        scheme = (parts.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise MediaError("%s url must be a data: URL or http(s)" % kind)
        if not host:
            raise MediaError("%s URL has no host" % kind)
        if "%" in host:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))
        port = port or (443 if scheme == "https" else 80)
        timeout = 20.0
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise MediaError("could not fetch the %s: timed out" % kind)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as e:
            raise MediaError("could not resolve the %s URL host" % kind) from e
        if not infos:
            raise MediaError("could not resolve the %s URL host" % kind)
        validated = []
        for info in infos:
            ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])
            if not allow_private and not _is_public_ip(ip):
                raise MediaError("%s URL host %s is not a public address" % (kind, host))
            validated.append(info[4][0])
        connect_ip = validated[0]
        path = parts.path or "/"
        target = urlunsplit(("", "", path, parts.query, ""))
        default_port = 443 if scheme == "https" else 80
        host_header = "[%s]" % host if ":" in host else host
        if port != default_port:
            host_header = "%s:%d" % (host_header, port)
        headers = {
            "Host": host_header,
            "User-Agent": "dsgx10-vision/1",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        if scheme == "https":
            if ssl_ctx is None:
                ssl_ctx = ssl.create_default_context()
            conn = _PinnedHTTPSConnection(host, port, connect_ip, timeout, ssl_ctx)
        else:
            conn = _PinnedHTTPConnection(host, port, connect_ip, timeout)
        try:
            conn.request("GET", target, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status in (301, 302, 303, 307, 308):
                location = resp.getheader("Location")
                if location:
                    # Close without reading the body: an unbounded 30x body must not be buffered.
                    conn.close()
                    nxt = urljoin(cur, location)
                    if (urlsplit(nxt).scheme or "").lower() not in ("http", "https"):
                        raise MediaError("%s URL redirected to an unsupported scheme" % kind)
                    cur = nxt
                    continue
            if status >= 400:
                raise MediaError("HTTP %d" % status)
            b = resp.read(limit + 1)
        finally:
            conn.close()
        if len(b) > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        return b
    raise MediaError("%s URL redirected too many times" % kind)


def _decode_base64_text(text, limit, kind):
    # Enforce the byte cap before decoding so a huge payload is never materialized.
    if not isinstance(text, str):
        raise MediaError("the %s data is not valid base64" % kind)
    if (len(text) // 4) * 3 > limit + 3:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    try:
        raw = base64.b64decode(text)
    except Exception as e:  # noqa: BLE001
        raise MediaError("the %s data is not valid base64" % kind) from e
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch(record, max_bytes=None, kind="image", deadline=None):
    """Image (or, for kind "video", clip) bytes from a record: http(s) with pinned public DNS, or data:
    / inline base64 decoded directly (never ip.load_image_bytes, whose local-path fallback must not be
    reachable over the API). The messages name the input by `kind`."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    if not isinstance(record, dict):
        raise MediaError("Cannot load %s from record" % kind)
    url = record.get("url")
    if isinstance(url, str) and url:
        low = url.lower()
        if low.startswith(("http://", "https://")):
            return _fetch_http(url, limit, kind, deadline)
        if low.startswith("data:"):
            header, sep, payload = url.partition(",")
            if not sep:
                raise MediaError("the %s data is not valid base64" % kind)
            if ";base64" not in header.lower():
                raise MediaError("the %s data is not valid base64" % kind)
            return _decode_base64_text(payload, limit, kind)
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    src = record.get("source")
    if isinstance(src, dict):
        if src.get("data") is not None:
            data = src["data"]
            if isinstance(data, bytes):
                if len(data) > limit:
                    raise MediaError("%s larger than %d bytes" % (kind, limit))
                return data
            return _decode_base64_text(data, limit, kind)
        if src.get("url"):
            return fetch({"url": src["url"]}, limit, kind, deadline)
    if record.get("data") is not None:
        data = record["data"]
        if isinstance(data, bytes):
            if len(data) > limit:
                raise MediaError("%s larger than %d bytes" % (kind, limit))
            return data
        return _decode_base64_text(data, limit, kind)
    raise MediaError("Cannot load %s from record: %s" % (kind, list(record.keys())))


def fetch_video(record):
    """A clip's bytes. Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        pass


def _run_decoder(clip, count, stderr_path):
    """Run video_frames.py in its own session, with stderr redirected to a bounded file (never captured
    unbounded in RAM). On timeout or error the whole process group is killed."""
    cmd = [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)]
    if not hasattr(subprocess, "Popen"):  # test doubles expose only run/TimeoutExpired
        return subprocess.run(cmd, capture_output=True, timeout=a.video_timeout_s, check=False)
    with open(stderr_path, "wb") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=a.video_timeout_s)
            return SimpleNamespace(returncode=proc.returncode, stdout=out, stderr=None)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            raise
        except BaseException:
            _kill_group(proc)
            raise


def _stderr_tail(stderr_path, result):
    tail = b""
    try:
        if stderr_path.exists():
            with open(stderr_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 4096))
                tail = f.read(4096)
    except OSError:
        tail = b""
    fake_err = getattr(result, "stderr", None)
    if not tail and isinstance(fake_err, (bytes, bytearray)):
        tail = bytes(fake_err)[-4096:]
    return tail


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= a.max_images:
        raise MediaError("invalid video frame budget")
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    for record in videos:
        if not isinstance(record, dict):
            raise MediaError("the video could not be processed")
        count = record.get("max_frames", 32)
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
            raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
        count = min(count, budget // len(videos))
        # Fetch OUTSIDE _video_lock: slow network I/O must not head-of-line block other requests.
        raw = fetch_video(record)
        with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
            clip = Path(tmp) / "clip"
            clip.write_bytes(raw)
            stderr_path = Path(tmp) / "stderr"
            try:
                with _video_lock:  # only the subprocess decode is serialized
                    result = _run_decoder(clip, count, stderr_path)
            except subprocess.TimeoutExpired as e:
                raise MediaError("video decoding timed out") from e
            stderr_tail = _stderr_tail(stderr_path, result)
        # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
        # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
        # client is told the clip is not a readable video.
        if stderr_tail.strip():
            log("video decoder stderr:", stderr_tail[-4096:].decode(errors="replace").strip())
        try:
            decoded = json.loads(result.stdout)
        except (ValueError, UnicodeError):
            decoded = None
        if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
            said = decoded.get("error") if isinstance(decoded, dict) else None
            if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                said = "not a readable video"
            raise MediaError(said)
        if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
            raise MediaError("not a readable video")
        results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
        log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


@torch.inference_mode()
def _check_image_bounds(raw: bytes):
    """Reject decompression bombs before the checkpoint's preprocessing decodes/converts the image."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise MediaError("image dimensions exceed the limit")
    except MediaError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise MediaError("image dimensions exceed the limit") from e
    except Exception:  # noqa: BLE001  (invalid images keep their original error from load_image)
        pass


@torch.inference_mode()
def measure(raw: bytes):
    """One image read and cut into ViT patches, and the layout of its span (the reference's load_image
    and image_token_types): CPU work. `types.numel()` is the rows the image will take, known here,
    before the ViT has run on it."""
    _check_image_bounds(raw)
    with torch.device("cuda"):  # the same default device as `encode`, as before the two were split
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(patches, types, grid):
    """A measured image's span rows [n, 5120] bf16 and its grid (the reference's encode_image +
    merge_image_embeddings, for one span)."""
    vit, aligner, delim = load()
    with torch.device("cuda"):  # set_default_device is per thread; the RoPE tables are made here
        return _encode(patches, types, grid, vit, aligner, delim)


def _encode(patches, types, grid, vit, aligner, delim):
    n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
    feats = aligner(vit(patches.to("cuda"), n_vit_h, n_vit_w), n_vit_h, n_vit_w)  # [n_llm_h * n_llm_w, 5120]
    assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
    t = types.to("cuda")
    span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device="cuda")
    span[t == ip.IMAGE_START] = delim["image_start"]
    span[t == ip.IMAGE_END] = delim["image_end"]
    span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
    span[t == ip.IMAGE] = feats.to(torch.bfloat16)
    return span, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def handle(req):
    global _cache_bytes, _cache_hits, _cache_misses
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    out, blobs = [], []
    deadline = time.monotonic() + 60.0
    for k, r in enumerate(recs, 1):
        t0 = time.time()
        # Fetch and CPU preprocessing happen OUTSIDE _lock: only the GPU forward pass is serialized.
        raw = fetch(r, deadline=deadline)
        digest = hashlib.sha256(raw).digest()
        hash64 = int.from_bytes(digest[:8], "little")
        hit = None
        if _cache_max_bytes > 0:
            with _cache_lock:
                if digest in _cache:
                    _cache.move_to_end(digest)
                    hit = _cache[digest]
                    _cache_hits += 1
        if hit is not None:
            rows, cached_hash64, g, blob = hit
            total += rows
            if total > limit:  # enforce the cap identically on a cache hit, before emitting anything
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, k, len(recs), total))
            ms = 1e3 * (time.time() - t0)
            blobs.append(blob)
            out.append({"rows": rows, "hash": cached_hash64, "grid": g, "ms": round(ms, 1),
                        "bytes": len(raw), "cached": True})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms [cache hit]")
            continue
        patches, types, grid = measure(raw)
        total += types.numel()
        if total > limit:  # stop here, before the ViT runs on this image: it and the rest are never encoded
            raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                              % (limit, k, len(recs), total))
        cached_entry = None
        with _lock:
            if _cache_max_bytes > 0:
                with _cache_lock:  # double-check: another thread may have populated this digest meanwhile
                    if digest in _cache:
                        _cache.move_to_end(digest)
                        cached_entry = _cache[digest]
                        _cache_hits += 1
            if cached_entry is not None:
                rows, cached_hash64, g, blob = cached_entry
                if rows != types.numel():
                    raise AssertionError("cached rows %d != measured rows %d" % (rows, types.numel()))
            else:
                span, g = encode(patches, types, grid)
                assert span.shape[0] == types.numel(), (span.shape, types.numel())
                torch.cuda.synchronize()
                rows = span.shape[0]
                blob = span.view(torch.int16).cpu().numpy().tobytes()
                if _cache_max_bytes > 0:
                    with _cache_lock:
                        _cache_misses += 1
                        if len(blob) <= _cache_max_bytes:
                            old = _cache.pop(digest, None)
                            if old is not None:
                                _cache_bytes -= len(old[3])
                            while _cache_bytes + len(blob) > _cache_max_bytes and _cache:
                                _, (_, _, _, old_blob) = _cache.popitem(last=False)
                                _cache_bytes -= len(old_blob)
                            _cache[digest] = (rows, hash64, g, blob)
                            _cache_bytes += len(blob)
        ms = 1e3 * (time.time() - t0)
        if cached_entry is not None:
            rows, cached_hash64, g, blob = cached_entry
            blobs.append(blob)
            out.append({"rows": rows, "hash": cached_hash64, "grid": g, "ms": round(ms, 1),
                        "bytes": len(raw), "cached": True})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms [cache hit]")
        else:
            blobs.append(blob)
            out.append({"rows": rows, "hash": hash64, "grid": g, "ms": round(ms, 1), "bytes": len(raw)})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms")
    return out, blobs


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        s = self.request
        try:
            s.settimeout(300)
        except OSError:
            pass
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            try:
                req = json.loads(recv_exact(s, n))
                if "videos" in req:
                    try:
                        hdr, data_chunks = {"ok": True, "videos": decode_videos(req)}, []
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, data_chunks = handle(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001  (the error goes back to the client as a 400)
                log("error:", repr(e))
                hdr, data_chunks = {"ok": False, "error": str(e)[:500]}, []
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
            _last = time.time()
            j = json.dumps(hdr).encode()
            total_bytes = sum(len(b) for b in data_chunks)
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", total_bytes))
            for chunk in data_chunks:
                if chunk:
                    s.sendall(chunk)


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    global _model
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                torch.cuda.empty_cache()
                log("idle: weights unloaded")


if __name__ == "__main__":
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        load()
    threading.Thread(target=unloader, daemon=True).start()
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port}")

    def _stop(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
