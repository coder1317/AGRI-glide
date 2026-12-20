"""Run a single Linux CPU job with package-temperature cooldowns and resource logging."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def mib(path, key):
    for line in Path(path).read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return 0


def monitor(log, command):
    temp = next(p.with_name("temp") for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
                if p.read_text().strip() == "x86_pkg_temp")
    cpus = sorted(os.sched_getaffinity(0))[:4]
    with log.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seconds", "package_c", "peak_rss_mib", "available_mib", "disk_gib", "paused"])
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-u", "-m", *command], env=env)
        paused = False
        try:
            os.sched_setaffinity(proc.pid, cpus)
            while proc.poll() is None:
                c = int(temp.read_text()) / 1000
                free = shutil.disk_usage(log.parent).free / 2**30
                available = mib("/proc/meminfo", "MemAvailable")
                rss = mib(f"/proc/{proc.pid}/status", "VmHWM")
                if free < 2 or available < 500:
                    raise RuntimeError("Low free resources")
                if c >= 90 and not paused:
                    proc.send_signal(signal.SIGSTOP)
                    paused = True
                elif paused and c <= 81:
                    proc.send_signal(signal.SIGCONT)
                    paused = False
                writer.writerow([round(time.monotonic()-start, 3), c, rss, available, round(free, 3), int(paused)])
                stream.flush()
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    monitor(args.log, args.command)
