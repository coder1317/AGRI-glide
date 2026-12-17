"""Find candidate relatives using indexed DCT signs, then check texture and luminance."""
import csv
from collections import defaultdict

import cv2
import numpy as np

from scripts.scan_images import CACHE


def orient(image, n):
    if n & 4:
        image = image.T
    if n & 2:
        image = image[::-1]
    if n & 1:
        image = image[:, ::-1]
    return image


def view(image, margin):
    if not margin:
        return image
    return cv2.resize(image[margin:-margin,margin:-margin], (48,48), interpolation=cv2.INTER_LINEAR)


def hashes(images):
    # Reversal changes DCT signs at odd frequencies. Transposition swaps axes.
    dct = np.stack([cv2.dct(x.astype(np.float32))[:8,:8] for x in images])
    parity = np.array([1,-1]*4, np.float32)
    for n in range(8):
        c = dct.transpose(0,2,1) if n & 4 else dct
        if n & 2:
            c = c * parity[:,None]
        if n & 1:
            c = c * parity
        yield np.packbits(c > 0, axis=2).reshape(-1,8).view("<u8").ravel()


def bands(h):
    for offset in (0,16,32,48):
        yield offset, (h >> offset) & 65535


def correlation(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / max(1., np.linalg.norm(a)*np.linalg.norm(b)))


def scores(a, b):
    def texture(x):
        x = x.astype(np.float32)
        return x - cv2.GaussianBlur(x,(5,5),1.0)
    return correlation(a,b), correlation(texture(a),texture(b))


def candidates(thumbs):
    original = next(hashes(thumbs)).tolist()
    index = defaultdict(list)
    for i,h in enumerate(original):
        for key in bands(h):
            index[key].append(i)
    # Ignore overloaded buckets (e.g. constant backgrounds).
    for margin in (0,2,4):
        for start in range(0,len(thumbs),1024):
            batch = [view(x,margin) for x in thumbs[start:start+1024]]
            for n,keys in enumerate(hashes(batch)):
                for i,h in enumerate(keys.tolist(),start):
                    js = set()
                    for key in bands(h):
                        bucket = index.get(key, ())
                        if len(bucket) <= 128:
                            js.update(bucket)
                    for j in sorted(js):
                        if i == j or (not margin and j < i):
                            continue
                        if (original[j]^h).bit_count() <= 10:
                            a = orient(batch[i-start], n)
                            light, detail = scores(a,thumbs[j])
                            if light >= .80:
                                yield i,j,margin,n,light,detail


if __name__ == "__main__":
    cv2.setNumThreads(1)
    thumbs = np.load(CACHE/"thumbs.npy", mmap_mode="r")
    with (CACHE/"pairs.tmp").open("w",newline="") as f:
        writer = csv.writer(f)
        for pair in candidates(thumbs):
            writer.writerow(pair)
    (CACHE/"pairs.tmp").replace(CACHE/"pairs.csv")


def confirmed(a, b, light, detail):
    # Black triangles from rotation can make unrelated leaves correlate.
    if light < .96 or detail < .78:
        return False
    center, texture = scores(a[8:-8,8:-8], b[8:-8,8:-8])
    return center >= .94 and texture >= .75
