"""Test an external leaf image using a manually selected v4 crop."""
import argparse
import json
import os
from pathlib import Path

from inference.pipeline import InferencePipeline
from models.deviation import KNOWN_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--crop", required=True, help="Known crop, for example tomato or apple")
    parser.add_argument("--checkpoint", default=os.getenv("AGRIGLIDE_CHECKPOINT"))
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("Set AGRIGLIDE_CHECKPOINT or pass --checkpoint")
    try:
        image = args.image.read_bytes()
    except OSError as error:
        parser.error(str(error))
    pipeline = InferencePipeline(args.checkpoint)
    if not pipeline.loaded:
        parser.error(pipeline.load_error)
    if pipeline.version != KNOWN_VERSION:
        parser.error("Expected an rgb-known-v4 inference checkpoint")
    result = pipeline.predict(image, crop=args.crop)
    if not result["success"]:
        parser.error(result["error"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
