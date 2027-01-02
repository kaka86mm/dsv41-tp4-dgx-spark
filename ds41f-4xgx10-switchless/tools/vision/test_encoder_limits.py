"""CPU tests of the encoder's request limits; needs torch (CPU is enough), no model, no GPU, no network.

    python3 -m unittest discover -s tools/vision -p test_encoder_limits.py -v

vision_encoder.py is imported with stand-ins for the checkpoint's own modules (image_processor, vision)
and for the ViT, so only the request handling runs: how many rows a request may take in total, where
encoding stops, and what the reply says.
"""
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import types
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_encoder(max_rows=100, cache_mib=64):
    """vision_encoder imported against a stand-in checkpoint directory, with --max-rows MAX_ROWS."""
    model = tempfile.mkdtemp(prefix="vision-test-model-")
    os.makedirs(os.path.join(model, "inference"))
    with open(os.path.join(model, "inference", "config.json"), "w") as f:
        json.dump({"vision_n_layers": 1}, f)
    ip = types.ModuleType("image_processor")

    def load_image_bytes(record):
        data = record.get("data") or record.get("url", "").split(",", 1)[-1]
        return base64.b64decode(data)

    ip.load_image_bytes = load_image_bytes
    vision = types.ModuleType("vision")
    vision.Aligner = vision.ViT = object
    vision.F = None
    saved = {k: sys.modules.get(k) for k in ("image_processor", "vision", "vision_encoder")}
    sys.modules.update({"image_processor": ip, "vision": vision})
    sys.modules.pop("vision_encoder", None)
    argv_list = ["vision_encoder.py", "--model", model, "--max-rows", str(max_rows)]
    if cache_mib is not None:
        argv_list += ["--cache-mib", str(cache_mib)]
    argv, sys.argv = sys.argv, argv_list
    sys.path.insert(0, HERE)
    try:
        import vision_encoder as enc
    finally:
        sys.argv = argv
        sys.path.remove(HERE)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    enc.calls = []

    def measure(raw):  # the "image" is its row count in ASCII: b"30" is an image of 30 rows
        enc.measured.append(raw)
        return raw, torch.zeros(int(raw), dtype=torch.int64), (1, 1, 1, 1)

    def encode(patches, types, grid):  # the ViT's stand-in: counts what is really encoded
        enc.calls.append(patches)
        return torch.zeros((types.numel(), 8), dtype=torch.bfloat16), grid

    enc.measured = []
    enc.measure = measure
    enc.encode = encode
    enc.torch.cuda.synchronize = lambda: None
    return enc


def payload_image(data):
    return {"url": "data:image/png;base64," + base64.b64encode(data).decode()}


def image(rows):
    return payload_image(str(rows).encode())


class RowLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = load_encoder(max_rows=100, cache_mib=0)

    def setUp(self):
        self.enc.calls.clear()
        self.enc.measured.clear()

    def test_default_cap_matches_the_front_end(self):
        self.assertEqual(self.enc.p.parse_args([]).max_rows, 40000)  # dsfront --max-image-rows

    def test_rows_up_to_the_cap_pass(self):
        out, blobs = self.enc.handle({"images": [image(30), image(30), image(40)]})
        self.assertEqual([i["rows"] for i in out], [30, 30, 40])
        self.assertEqual(len(blobs), 3)
        self.assertEqual([len(b) for b in blobs], [30 * 8 * 2, 30 * 8 * 2, 40 * 8 * 2])
        self.assertEqual(sum(len(b) for b in blobs), 100 * 8 * 2)

    def test_rows_over_the_cap_stop_at_the_image_that_crosses_it(self):
        with self.assertRaises(self.enc.TooManyRows) as e:
            self.enc.handle({"images": [image(30)] * 3 + [image(11)] + [image(30)] * 6})
        self.assertEqual(str(e.exception), "at most 100 image tokens per request; the first 4 of 10 images already take 101")
        self.assertEqual(len(self.enc.measured), 4, "the six images after it are not even read")
        self.assertEqual(self.enc.calls, [b"30"] * 3, "the image that crosses the cap is refused before the ViT runs on it")

    def test_41_full_size_images_cost_40_encodes(self):
        enc = load_encoder(max_rows=40000, cache_mib=0)
        with self.assertRaises(enc.TooManyRows) as e:
            enc.handle({"images": [image(994)] * 41})
        self.assertEqual(str(e.exception), "at most 40000 image tokens per request; the first 41 of 41 images already take 40754")
        self.assertEqual(len(enc.calls), 40)
        enc.calls.clear()
        out, _ = enc.handle({"images": [image(994)] * 40})
        self.assertEqual((len(out), len(enc.calls)), (40, 40))

    def test_a_request_can_lower_the_cap_but_not_raise_it(self):
        self.assertEqual(self.enc.row_limit({"max_rows": 50}), 50)
        with self.assertRaisesRegex(self.enc.TooManyRows, "at most 50 image tokens"):
            self.enc.handle({"images": [image(30), image(30)], "max_rows": 50})
        self.assertEqual(self.enc.row_limit({"max_rows": 100000}), 100)
        for ignored in (None, True, "50", 0, -1, 2.5, [50]):
            self.assertEqual(self.enc.row_limit({"max_rows": ignored}), 100, ignored)

    def test_the_reply_says_too_many_rows(self):
        srv = self.enc.S(("127.0.0.1", 0), self.enc.H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            def ask(req):
                with socket.create_connection(srv.server_address, timeout=10) as s:
                    body = json.dumps(req).encode()
                    s.sendall(struct.pack("<I", len(body)) + body)
                    (n,) = struct.unpack("<I", self.enc.recv_exact(s, 4))
                    hdr = json.loads(self.enc.recv_exact(s, n))
                    (m,) = struct.unpack("<Q", self.enc.recv_exact(s, 8))
                    return hdr, self.enc.recv_exact(s, m)

            hdr, data = ask({"images": [image(60), image(60)], "max_rows": 40000})
            self.assertEqual((hdr["ok"], hdr["code"], data), (False, "too_many_rows", b""))
            self.assertTrue(hdr["error"].startswith("at most 100 image tokens per request"))
            hdr, data = ask({"images": [image(60), image(40)], "max_rows": 40000})
            self.assertTrue(hdr["ok"])
            self.assertEqual(len(data), 100 * 8 * 2)
            out, blobs = self.enc.handle({"images": [image(60), image(40)]})
            self.assertEqual(len(blobs), 2)
            self.assertEqual(data, b"".join(blobs), "multi-image wire bytes concatenate per-image chunks")
            self.assertNotEqual(blobs[0], blobs[1], "distinct images carry distinct byte content")
            hdr, data = ask({"images": []})
            self.assertEqual((hdr["ok"], hdr.get("code")), (False, None), "other errors carry no code")
        finally:
            srv.shutdown()
            srv.server_close()


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.enc = load_encoder(max_rows=100)

    def test_cache_hit_skips_measure_and_encode(self):
        enc = self.enc
        out, blobs = enc.handle({"images": [image(30), image(30)]})
        self.assertEqual((len(enc.measured), len(enc.calls)), (1, 1))
        self.assertEqual(out[0]["rows"], out[1]["rows"])
        self.assertEqual(out[0]["hash"], out[1]["hash"])
        self.assertTrue(out[1].get("cached"))
        self.assertEqual(len(blobs), 2)
        self.assertEqual(blobs[0], blobs[1], "cache hit returns the exact same blob bytes")
        self.assertEqual(enc._cache_stats()["hits"], 1)

    def test_cache_hit_enforces_max_rows(self):
        enc = self.enc
        enc.handle({"images": [image(60)]})
        enc.measured.clear()
        enc.calls.clear()
        with self.assertRaises(enc.TooManyRows) as e:
            enc.handle({"images": [image(60), image(60)], "max_rows": 100})
        self.assertEqual(str(e.exception), "at most 100 image tokens per request; the first 2 of 2 images already take 120")
        self.assertEqual(enc.measured, [])
        self.assertEqual(enc.calls, [])

    def test_mixed_hit_and_miss_enforces_prompt_order_cap(self):
        enc = self.enc
        enc.handle({"images": [image(60)]})
        enc.measured.clear()
        enc.calls.clear()
        with self.assertRaises(enc.TooManyRows) as e:
            enc.handle({"images": [image(60), image(50), image(10)], "max_rows": 100})
        self.assertEqual(str(e.exception), "at most 100 image tokens per request; the first 2 of 3 images already take 110")
        self.assertEqual(enc.measured, [b"50"])
        self.assertEqual(enc.calls, [])

    def test_cache_lru_eviction_and_zero_disable(self):
        enc = self.enc
        blob_bytes = 10 * 8 * 2  # the encode stand-in returns 8 bf16 columns
        enc._cache_max_bytes = 2 * blob_bytes
        a_img, b_img, c_img = payload_image(b"10"), payload_image(b"010"), payload_image(b"0010")
        enc.handle({"images": [a_img]})
        enc.handle({"images": [b_img]})
        enc.measured.clear()
        enc.calls.clear()
        out, _ = enc.handle({"images": [a_img]})
        self.assertTrue(out[0].get("cached"))
        self.assertEqual((len(enc.measured), len(enc.calls)), (0, 0))
        enc.handle({"images": [c_img]})
        da, db, dc = (hashlib.sha256(p).digest() for p in (b"10", b"010", b"0010"))
        self.assertIn(da, enc._cache)
        self.assertNotIn(db, enc._cache)
        self.assertIn(dc, enc._cache)
        self.assertEqual(enc._cache_bytes, 2 * blob_bytes)
        # cache_mib=0 disables caching entirely
        enc0 = load_encoder(max_rows=100, cache_mib=0)
        out0, _ = enc0.handle({"images": [image(30), image(30)]})
        self.assertEqual((len(enc0.measured), len(enc0.calls)), (2, 2))
        self.assertEqual(len(enc0._cache), 0)
        self.assertEqual(enc0._cache_bytes, 0)
        self.assertFalse(out0[1].get("cached", False))

    def test_env_negative_cache_mib_clamps_to_zero_and_disables(self):
        old = os.environ.get("VISION_CACHE_MIB")
        os.environ["VISION_CACHE_MIB"] = "-1"
        try:
            enc = load_encoder(max_rows=100, cache_mib=None)
        finally:
            if old is None:
                os.environ.pop("VISION_CACHE_MIB", None)
            else:
                os.environ["VISION_CACHE_MIB"] = old
        self.assertEqual(enc.a.cache_mib, 0)
        self.assertEqual(enc._cache_max_bytes, 0)
        out, _ = enc.handle({"images": [image(30), image(30)]})
        self.assertEqual((len(enc.measured), len(enc.calls)), (2, 2))
        self.assertEqual(len(enc._cache), 0)
        self.assertFalse(out[1].get("cached", False))
        self.assertEqual(enc._cache_stats()["misses"], 0)
        self.assertEqual(enc._cache_stats()["hits"], 0)

    def test_cache_distinct_bytes_not_aliased(self):
        enc = self.enc
        out, blobs = enc.handle({"images": [image(30), image(31)]})
        self.assertEqual([i["rows"] for i in out], [30, 31])
        self.assertEqual((len(enc.measured), len(enc.calls)), (2, 2))
        self.assertFalse(out[0].get("cached", False))
        self.assertFalse(out[1].get("cached", False))
        self.assertEqual(len(blobs), 2)
        self.assertEqual([len(b) for b in blobs], [30 * 8 * 2, 31 * 8 * 2])
        self.assertEqual(sum(len(b) for b in blobs), (30 + 31) * 8 * 2)


if __name__ == "__main__":
    unittest.main()
