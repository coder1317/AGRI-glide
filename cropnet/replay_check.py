"""Spot-check cached validation replay against uncached RGB and the real AGRINet pipeline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import Config
from inference.pipeline import InferencePipeline
from .compare import POST
from .data import CROPS, Leaves
from .experiments import folder, load, read_rgb
from .train import setup


@torch.inference_mode()
def main(root):
    setup()
    pipe = InferencePipeline(POST / "epoch18.pth")
    assert pipe.loaded and pipe.epoch == 18
    data = Leaves("validation")
    identity, quality = torch.load(root / "validation_quality.pt", weights_only=True)
    assert identity == data.identity
    records = {}
    for name in "ABC":
        model = load(name, folder(root, name) / "best_macro_f1.pth")
        y, logits, disease = torch.load(root / ("eval-" + name) / "scores.pt", weights_only=True)
        wrong = y != logits.argmax(1)
        indices = [int(((y == i) & quality).nonzero()[0]) for i in range(len(CROPS))]
        indices += (wrong & quality).nonzero().flatten()[:15].tolist()
        indices += (~quality).nonzero().flatten()[:5].tolist()
        captured = []
        hook = pipe.model.register_forward_hook(lambda m, inputs, outputs: captured.append(outputs[0]))
        accepted = 0
        errors = []
        for i in indices:
            rgb = read_rgb(data.rows[i])
            key = model.predict(rgb)["crop"]
            assert key == CROPS[int(logits[i].argmax())]
            result = pipe.predict(rgb, crop=key)
            assert result["success"]
            if not quality[i]:
                assert not captured and not result["accepted"]
                continue
            score, top = disease[i].softmax(0).max(0)
            label = pipe.label_map[int(top)]
            actual = captured.pop()[0]
            assert actual.argmax() == top
            errors.append(float((actual.softmax(0) - disease[i].softmax(0)).abs().max()))
            expected = score.item() >= Config.CONF_THRESHOLD and label.partition("___")[0] == key
            assert result["accepted"] == expected
            if expected:
                assert result["disease"] == label
                accepted += 1
        hook.remove()
        records[name] = dict(n=len(indices), accepted=accepted, mismatched_crop=int(wrong[indices].sum()),
                             max_disease_prob_difference=float(np.max(errors)))
    print(records)
    with (root / "replay_check.json").open("x") as stream:
        json.dump(records, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
