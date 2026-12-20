"""Decode a bounded set of timestamped video frames. Run in a subprocess with a timeout."""
import argparse
import base64
import io
import json
import math
import sys

import av
from PIL import Image

av.logging.set_level(av.logging.FATAL)

MAX_SIDE = 8192
MAX_PIXELS = 16_777_216
MAX_DECODED_FRAMES = 20_000

_MEM_LIMITED = False


def _limit_memory():
    """Cap address space at 2 GiB so a crafted video cannot exhaust the host (best effort)."""
    global _MEM_LIMITED
    if _MEM_LIMITED:
        return
    try:
        import resource

        limit = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass
    _MEM_LIMITED = True


class VideoError(ValueError):
    """The clip cannot be used; the message is ours, in plain words, and safe to show to a client."""


def _check_dimensions(width, height):
    if width is None or height is None:
        return
    if width > MAX_SIDE or height > MAX_SIDE or (width * height) > MAX_PIXELS:
        raise VideoError("video resolution exceeds limit")


def sample(raw, max_frames):
    """Up to max_frames timestamped frames of the clip. Whatever goes wrong, the error is a VideoError:
    one of our own messages, or "not a readable video" for anything the decoder or the image library
    raises (their text, such as "[Errno 1094995529] Invalid data found when processing input: '<none>'",
    stays out of the answer; the cause is chained for the log)."""
    try:
        return _sample(raw, max_frames)
    except VideoError:
        raise
    except Exception as e:  # noqa: BLE001  (PyAV, Pillow, MemoryError, ...)
        raise VideoError("not a readable video") from e


def _sample(raw, max_frames):
    if not 1 <= max_frames <= 100:
        raise VideoError("max_frames must be an integer between 1 and 100")
    # BytesIO supplies the clip. Nested network/file protocols (e.g. playlists) stay disabled.
    with av.open(io.BytesIO(raw), options={"protocol_whitelist": ""}) as container:
        if not container.streams.video:
            raise VideoError("the clip has no video stream")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        _check_dimensions(stream.width, stream.height)
        start = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base) if stream.duration else float(container.duration or 0) / av.time_base
        if not math.isfinite(duration) or duration <= 0:
            raise VideoError("video duration is unavailable")
        fps = float(stream.average_rate or 0)
        available = stream.frames or (max(1, math.ceil(duration * fps)) if fps > 0 else max_frames)
        count = min(max_frames, available)
        end = max(0.0, duration - (1 / fps if fps > 0 else 0.001))
        targets = [start + (end * i / (count - 1) if count > 1 else 0) for i in range(count)]
        frames = []
        total_bytes = 0
        decoded_frames = 0
        stream_iter = None
        have_any = False
        seq_mode = False
        last_seek_key_rel = -1e30
        cur_rel_ts = -1e30
        prev_ts = 0.0

        def next_frame():
            nonlocal stream_iter, decoded_frames
            if stream_iter is None:
                stream_iter = container.decode(stream)
            try:
                frame = next(stream_iter)
            except StopIteration:
                stream_iter = None
                return None
            decoded_frames += 1
            if decoded_frames > MAX_DECODED_FRAMES:
                raise VideoError("video exceeds frame decode budget")
            return frame

        def frame_rel(frame):
            if frame.pts is None:
                return None
            return float(frame.pts * stream.time_base) - start

        for target in targets:
            target_rel = max(0.0, target - start)
            need_seek = not have_any or (not seq_mode and stream_iter is not None
                                         and target_rel - cur_rel_ts > 5.0)
            selected = None
            if need_seek:
                container.seek(max(0, int(target / stream.time_base)), stream=stream, backward=True)
                stream_iter = None
                first = next_frame()
                if first is None:
                    raise VideoError("could not decode a requested video frame")
                key_rel = frame_rel(first)
                if have_any and key_rel is not None:
                    # A seek that lands at/before a keyframe we already passed (a single-keyframe
                    # clip always lands at t=0) would be a seek storm: decode sequentially from here.
                    if key_rel <= last_seek_key_rel + 1e-6 or key_rel < cur_rel_ts - 1e-6:
                        seq_mode = True
                if key_rel is not None:
                    last_seek_key_rel = max(last_seek_key_rel, key_rel)
                selected = first
                have_any = True
                rel = key_rel
                while rel is None or rel < target_rel - 1e-6:
                    f = next_frame()
                    if f is None:
                        break
                    selected = f
                    rel = frame_rel(f)
            else:
                while True:
                    f = next_frame()
                    if f is None:
                        break
                    selected = f
                    rel = frame_rel(f)
                    if rel is not None and rel >= target_rel - 1e-6:
                        break
            if selected is None:
                if need_seek or not have_any:
                    raise VideoError("could not decode a requested video frame")
                raise VideoError("could not decode a requested video frame")
            rel = frame_rel(selected)
            if rel is not None:
                cur_rel_ts = rel
            if selected.width is None or selected.height is None or selected.width > MAX_SIDE or selected.height > MAX_SIDE or (selected.width * selected.height) > MAX_PIXELS:
                raise VideoError("video resolution exceeds limit")
            image = selected.to_image().convert("RGB")
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=85)
            data = base64.b64encode(buf.getvalue()).decode()
            total_bytes += len(data)
            if total_bytes > 64 << 20:
                raise VideoError("decoded video frames exceed 64 MiB")
            timestamp = max(0.0, rel) if rel is not None else target_rel
            # Clamp monotonically into [prev_ts, duration] so rounding/PTS jitter never yields
            # a decreasing or out-of-range timestamp (which the front-end rejects as 503).
            timestamp = min(duration, max(prev_ts, timestamp))
            prev_ts = timestamp
            frames.append({"timestamp": round(timestamp, 3), "url": "data:image/jpeg;base64," + data})
        return {"duration": round(duration, 3), "frames": frames}


if __name__ == "__main__":
    _limit_memory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--max-frames", type=int, default=32)
    args = parser.parse_args()
    try:
        with open(args.input, "rb") as f:
            result = sample(f.read(), args.max_frames)
        print(json.dumps({"ok": True, **result}))
    except VideoError as e:
        if e.__cause__ is not None:  # the decoder's own words: for the encoder's log, not for the client
            print("video decoder: %r" % (e.__cause__,), file=sys.stderr)
        print(json.dumps({"ok": False, "error": str(e)}))
        raise SystemExit(1)
    except Exception as e:  # noqa: BLE001  (reading the file)
        print("video decoder: %r" % (e,), file=sys.stderr)
        print(json.dumps({"ok": False, "error": "not a readable video"}))
        raise SystemExit(1)
