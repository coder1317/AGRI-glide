"""Linux batch-one pipeline benchmark using stored validation images."""
import argparse
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from config import Config
from data.known import KnownDataset, contract
from data.manifest import checksum
from inference.pipeline import InferencePipeline
from scripts.post20_test import SELECTED


def rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024


def benchmark(folder, threads):
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    path = folder / "epoch18.pth"
    if checksum(path) != SELECTED:
        raise ValueError("Unexpected checkpoint")
    base = rss()
    start = perf_counter()
    pipe = InferencePipeline(path)
    if not pipe.loaded:
        raise RuntimeError(pipe.load_error)
    load_ms = 1000 * (perf_counter() - start)
    loaded = rss()
    val = KnownDataset("validation", contract())
    order = np.random.default_rng(42).permutation(len(val))
    samples = []
    rejected = 0
    calls = []

    def capture(module, args):
        calls.append(args)

    hook = pipe.model.register_forward_pre_hook(capture)
    for idx in order:
        name, _, crop, _ = val.samples[idx]
        data = (Path(Config.DATA_DIR) / name).read_bytes()
        result = pipe.predict(data, crop)
        if not result["success"]:
            raise RuntimeError(result)
        if "timing_ms" not in result:
            rejected += 1
            continue
        if len(calls) != 1:
            raise RuntimeError("Expected exactly one model call")
        x, f, _ = val[idx]
        actual_x, actual_f = calls.pop()
        assert torch.equal(x, actual_x[0]) and torch.equal(f, actual_f[0])
        samples.append((data, crop))
        if len(samples) == 100:
            break
    hook.remove()
    assert len(samples) == 100
    for data, crop in samples[:10]:
        pipe.predict(data, crop)
    timings = []
    for data, crop in samples:
        start = perf_counter()
        result = pipe.predict(data, crop)
        timings.append(dict(**result["timing_ms"], wall=1000 * (perf_counter() - start)))
    summary = dict(machine=platform.machine(), torch=torch.__version__, threads=threads,
                   n=len(samples), skipped_quality=rejected, load_ms=load_ms,
                   base_mib=base, loaded_mib=loaded, final_mib=rss(),
                   max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   p50_p95_ms={k: np.percentile([t[k] for t in timings], [50, 95]).tolist()
                               for k in timings[0]})
    with (folder / f"benchmark-{threads}.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    benchmark(args.folder, args.threads)
