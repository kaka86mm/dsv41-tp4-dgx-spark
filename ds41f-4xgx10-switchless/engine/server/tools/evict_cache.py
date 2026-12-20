"""Drop this box's page cache of big model/engram/checkpoint/spill/build files before the engine starts.
On GB10 a CUDA allocation sees only free pages, not reclaimable cache (docs/findings.md), and a box
can hold >16 GiB of cache from engram-src, HuggingFace checkpoint blobs (e.g. read by vision_encoder),
spilled session files, or build outputs. The engine reads its files with O_DIRECT, so their cache is
never of use to it. posix_fadvise needs no root and drops only clean cached pages; the files are
untouched. Prints this box's MemFree and MemAvailable before and after.

  python3 evict_cache.py [FILE_DIR_OR_GLOB...]   # this project's paths below, and these (run4.sh and
                                                 # service.sh pass the fleet file's for the box's rank)
A leading ~/ is this box's home directory."""
import glob
import os
import sys

GLOBS = [
    "~/DeepSeek-V4.1-Flash*/*.safetensors", "/data/models/DeepSeek-V4.1-Flash*/*.safetensors",
    "~/dsv41-4x-ring/engram/*.bin", "/data/models/dsv41-engram/*.bin",
    "~/dsgb10/engram/*.bin", "~/dsgb10/engram-src/*.bin",
    "/data/dsgb10/engram/*.bin", "~/dsgb10/weights/*.dsw", "/data/dsgb10/weights/*.dsw",
    "~/dsgb10/ckpt-ablit/*", "~/dsgb10/spill/*",
    "~/ds1214/weights/*.dsw", "~/ds1214/engram/*.bin", "~/ds1214/engram-src/*",
    "~/ds1214/hf-official/*", "~/ds1214/spill/*", "~/ds1214/vision-ckpt/*",
    "~/.cache/huggingface/hub/blobs/*", "~/.cache/huggingface/hub/blobs/*/*",
    "~/.cache/huggingface/tensorfold-dsv41/*/*/*",
]

DIRS = [
    "~/dsgb10",
    "~/ds1214",
    "~/.cache/huggingface",
    "~/models/DeepSeek-V4.1-Flash-1214",
    "~/pico-v2/ds41f-4xgx10-switchless/engine/build",
    "~/pico-v2/ds41f-4xgx10-switchless/frontend/target",
    "~/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/build",
] + ([os.environ["CKPT"]] if os.environ.get("CKPT") else []) \
  + ([os.environ["DSGB10_PROD_DIR"]] if os.environ.get("DSGB10_PROD_DIR") else [])


def mem_gib(field):
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def evict_file(p, seen, min_bytes=1 << 20):
    """fadvise one file; return 1 only when the call succeeded (never count failures)."""
    try:
        rp = os.path.realpath(p)
        st = os.stat(rp)
        if not os.path.isfile(rp) or st.st_size < min_bytes:
            return 0
        fk = (st.st_dev, st.st_ino)
        if fk in seen:
            return 0
        fd = os.open(rp, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        seen.add(fk)
        return 1
    except OSError:
        return 0


def evict_dir(ep, seen, min_bytes=1 << 20, recurse=True):
    n = 0
    if recurse:
        for dp, _, fns in os.walk(ep):
            for fn in fns:
                n += evict_file(os.path.join(dp, fn), seen, min_bytes=min_bytes)
    else:
        try:
            with os.scandir(ep) as it:
                for entry in it:
                    if entry.is_file():
                        n += evict_file(entry.path, seen, min_bytes=min_bytes)
        except OSError:
            pass
    return n


def evict_any(path, seen, min_bytes=1 << 20, recurse=True):
    n = 0
    ep = os.path.expanduser(path)
    if os.path.isdir(ep):
        return evict_dir(ep, seen, min_bytes=min_bytes, recurse=recurse)
    for p in glob.glob(ep):
        if os.path.isdir(p):
            n += evict_dir(p, seen, min_bytes=min_bytes, recurse=recurse)
        else:
            n += evict_file(p, seen, min_bytes=min_bytes)
    return n


def evict_explicit(path, seen, min_bytes=1 << 20):
    """An explicit path is a file or a rank's spill dir: do not walk a full tree for it."""
    ep = os.path.expanduser(path)
    if os.path.isdir(ep):
        return evict_dir(ep, seen, min_bytes=min_bytes, recurse=False)
    if os.path.exists(ep):
        return evict_file(ep, seen, min_bytes=min_bytes)
    return evict_any(ep, seen, min_bytes=min_bytes, recurse=False)


free_before = mem_gib("MemFree")
avail_before = mem_gib("MemAvailable")
seen = set()
evicted = 0
for g in GLOBS:
    evicted += evict_any(g, seen)
for d in DIRS:
    root = os.path.expanduser(d)
    if os.path.isdir(root):
        evicted += evict_any(root, seen)
for arg in sys.argv[1:]:
    evicted += evict_explicit(arg, seen)
print(
    f"{os.uname().nodename}: MemFree {free_before:.1f} -> {mem_gib('MemFree'):.1f} GiB, "
    f"MemAvailable {avail_before:.1f} -> {mem_gib('MemAvailable'):.1f} GiB "
    f"after dropping model/spill/cache files ({evicted} files)"
)
