"""Drop the clean page-cache pages of the given files/directories/globs (posix_fadvise DONTNEED, no root):
on GB10 the page cache competes with CUDA allocations."""
import glob
import os
import sys


def mem_gib(field):
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


os.sync()
avail0 = mem_gib("MemAvailable")
n = 0
seen = set()
for raw in sys.argv[1:]:
    expanded = os.path.expanduser(raw)
    matches = glob.glob(expanded) or [expanded]
    for root in matches:
        paths = [root] if os.path.isfile(root) else [
            os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
        ]
        for p in paths:
            try:
                st = os.stat(p)
                fk = (st.st_dev, st.st_ino)
                if fk in seen:
                    continue
                seen.add(fk)
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1
            finally:
                os.close(fd)
print(
    f"{os.uname().nodename}: fadvised {n} files "
    f"(MemAvailable {avail0:.1f} -> {mem_gib('MemAvailable'):.1f} GiB)"
)
