# AGRINet split v1

CSV inventories and metadata referenced below are local research files. Deployment does not require them.

Use the three active CSVs with the original combined directory as the root.
The first path component is the **old storage location**. Only the containing
CSV and its split column determine membership. No images are copied.
Original source paths are relative to the parent of the combined directory.

| Partition | Images | Groups |
|---|---:|---:|
| Training | 59,202 | 32,241 |
| Validation | 12,693 | 6,905 |
| Reserved test | 12,681 | 6,912 |
| Active | 84,576 | 46,058 |

Every original file is accounted for. The 299 quarantined files and 1,665
redundant copies are excluded. The original 61 labels span 18 crop prefixes.
Each split has all 61 labels. The active class imbalance is 2,022 to 208
(9.72×), up from 2,022 to 230 (8.79×). Some mango classes have as few as
three groups in a held-out split. Raw image counts overstate statistical power.

- [Class totals, split counts and group counts](classes.csv)
- [Crop totals and healthy counts](crops.csv)
- [Resolution histogram, mappings, checksums and RGB statistics](metadata.json)
- [Quarantine review](quarantine.csv) includes every path, source path,
  label, raw SHA-256, decoded-pixel hash and connected group. Sort by group
  and then SHA-256 to review related entries together.
- [Redundant copies](redundant.csv) share an exact group with the retained
  lexicographically first path. [Group membership](duplicate_groups.csv)
  includes all members of non-singleton split groups.
- [Visual matches](visual_links.csv) and [reviewed links](../../data/reviewed_links.csv)
  record additional connections. [Numerical feature profile](features.csv)
  covers 32 training examples per class.

## Provenance and acquisition

The previous project's merge_datasets.py identified five local source roots.
All 86,540 files were byte-equal to the corresponding source file. This
establishes local provenance only. Publisher, license, farm and capture
lineage remain unverified.

| Local source | Files | Evidence and concerns |
|---|---:|---|
| New Plant Diseases Dataset (Augmented), training directory | 70,295 | UUIDs and capture names, rotations, flips, pixel and color variants. Many single leaves against simple backgrounds. Corn rust includes names without UUIDs. |
| Wheat plant diseases, extracted training directory | 5,852 | Numbered files, field scenes, composites and watermarked images. All exact conflicts came from here. |
| Rice leaf diseases | 4,684 | Numbered series, rotation and reflection variants, close-ups and field scenes. All 1,460 Leafsmut filenames use BLAST. This naming discrepancy requires source or expert verification before interpreting that class. No label was inferred from the filename. |
| Mango leaf disease | 4,000 | Timestamped photos, pale backgrounds and repeated custom resizes. |
| Cotton leaf disease | 1,709 | Numbered names, copies, variable backgrounds and apparent color changes. |

Median outer-border brightness on 48-pixel grayscale thumbnails was 190.36
for mango and 117.80 for wheat. Such differences can make source recognition
a shortcut. Source holdout would remove whole classes because each label
has one observed source. An external same-label field collection is needed.
Five wheat files named as PNG contain WebP data. Actual file
signatures total 84,871 JPEG, 1,664 PNG and 5 WebP. There are 3,265 distinct
dimensions, including 70,832 images at 256 × 256 and 4,686 at 300 × 300.

## Independence checks

| Original duplicate groups | SHA-256 | Decoded pixels |
|---|---:|---:|
| Unique contents | 84,789 | 84,738 |
| Repeated contents | 1,632 | 1,679 |
| Extra copies | 1,751 | 1,802 |
| Repeated within train / validation / test | 800 / 39 / 35 | 823 / 40 / 37 |
| Train–validation / train–test / validation–test | 395 / 373 / 82 | 402 / 386 / 84 |
| Conflicting labels | 111 | 111 |

Counts overlap. Pixel hashes include dimensions and decoded OpenCV BGR8
bytes. The 111 conflicting hashes cover 237 files. Of those hashes, 102
occur under both Wheat Black Rust and Wheat Brown Rust. The same bytes exist
under both original labels, so source lookup cannot adjudicate them.
Another 62 related files were quarantined through visual grouping. No
conflicting component was assigned a majority label.

The reconstruction joins exact matches, NewAug UUIDs and derivative names,
then visual matches. DCT sign hashes use four indexed 16-bit bands, buckets
of at most 128, Hamming distance at most 10, eight orientations and centered
crop margins of 0, 2 or 4 pixels per side at 48 × 48. Candidate luminance
and high-pass texture correlations must reach 0.96 and 0.78 globally and
0.94 and 0.75 in the central 32 × 32. This center check rejected misleading
matches from shared black rotation borders.

Calibration used 100 original training images per source. Given correct
alignment, 500/500 brightness and contrast edits, 500/500 rotations, 500/500
flips, 486/500 JPEG quality-80 edits, and 416/500 resize round trips passed.
Zero of 500 random same-class controls passed. These are score checks on
thumbnails, not end-to-end recall estimates or expert-confirmed negatives.

A separate visual review covered 77 remaining wheat candidate group pairs.
28 links were supported by local SIFT geometry on 320 × 320 grayscale views
with a 0.70 neighbor ratio, affine RANSAC at 3 pixels, at least 20 inliers
and at least 20% convex-hull coverage. One watermarked wheat image had
118 inliers across two disease labels. Reviewed links are applied by file
hash. They are conservative split constraints, not biological diagnoses.

16,901 near groups join distinct exact contents, including named derivatives.
Mango photos in the same class with successive timestamps within 15 seconds
are also held together as bursts. The split uses seed 42, largest families
first and relative squared count error per class. The validation checks found
zero shared file, pixel, family, near or burst groups between active splits.
Both builds from the same scan agreed byte for byte on the split files.
Unknown acquisition histories, arbitrary crops, severe transformations,
unidentified same-plant captures and threshold misses remain possible.
The reconstructed test data also shares historical exposure with earlier
experiments. Reserve it for final evaluation and collect new field data.

## Reproduction on Linux x86-64

This workspace already has a project-local CPython 3.12.14 runtime and
.venv. Neither directory is tracked. On a fresh checkout with uv available
the following commands recreate the pinned environment without changing
system Python.

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.python-runtime"
uv python install 3.12.14 --no-bin
uv venv --python 3.12.14 .venv
uv pip sync --python .venv/bin/python --index https://download.pytorch.org/whl/cpu requirements-cpu.lock
```

From the repository root set AGRIGLIDE_DATA_DIR to the original combined
directory. Use the verified local path on this computer.

```bash
source .venv/bin/activate
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
python -m scripts.check_manifest dataset_manifests/v1
python -m pytest -q
python -m training.train --manifest dataset_manifests/v1 --quick_test
```

The last command is an isolated CPU smoke test. It uses 32 training and
32 validation images and writes a fresh run directory. Always specify
the manifest for v3. Folder mode remains available for historical work.

To rebuild into a new empty location, retain the five sibling source
directories in the layout recorded in scripts/scan_images.py. Run every
stage in order. Cache row indices belong to one scan only. The review
script reads v1 and writes a local contact sheet and path index. The code
refuses to overwrite an existing output directory.

```bash
python -m scripts.scan_images
python -m scripts.near_images
python -m scripts.reconstruct dataset_manifests/rebuild
python -m scripts.check_manifest dataset_manifests/rebuild --fit
python -m scripts.profile_manifest dataset_manifests/rebuild
python -m scripts.review_images
```

Compare active CSV checksums with metadata.json. Training statistics use
only the original, unaugmented 224 × 224 center crop of each training row
after resizing to 256 × 256. The complete check re-decodes every original
file, verifies its hashes and recomputes the moments. The test split is
never passed through the model by the audit or the smoke test.
