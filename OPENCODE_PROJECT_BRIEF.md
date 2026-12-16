# Agri Glide project brief for OpenCode

I want you to help me build Agri Glide in this repository. When I upload a leaf image, the system should identify the crop automatically and tell me whether it looks healthy or matches a supported condition. A custom CNN should make the first prediction. If it is uncertain, a trained deviation engine should compare the image with reference profiles built from **both healthy and diseased examples** and decide whether there is enough evidence to confirm or revise the CNN’s prediction. I want the system to say when it cannot identify the crop or condition reliably.

Agri Glide is part of a drone crop-monitoring project. Start with the image upload workflow. Close-up field photos are the first target. Use drone frames for detailed classification once we have evidence that the camera captures the symptoms clearly enough at the intended distance. The upload flow must work without the user supplying a crop name.

## Start with the existing repository

- Read [models/hybrid.py](models/hybrid.py) for the custom AGRI-Net backbone and its existing output heads, and [models/deviation.py](models/deviation.py) for the image measurements and 78-value feature vector.
- Read [data/dataset.py](data/dataset.py) and [training/train.py](training/train.py) to understand the current data splits, labels, and training flow. The existing labels combine crop and condition, such as `Tomato___Early_blight`.
- Read [inference/pipeline.py](inference/pipeline.py), [inference/gate.py](inference/gate.py), and [server/app.py](server/app.py) to trace what happens when a user uploads an image. The browser page is in [server/templates/index.html](server/templates/index.html).
- Check [artifacts/eval_summary.json](artifacts/eval_summary.json) for the previous evaluation. It reports 82.76% disease classification accuracy on 13,007 test images under the old pipeline. Treat it as a historical result for that evaluation setup.

The current training loader builds deviation features using the true crop, and live inference passes `"unknown"`, which falls back to a zero vector for the reference. Fix that mismatch by comparing against proposed crop candidates during both training and inference. Keep existing checkpoints and evaluation reports available by writing new artifacts to a separate run directory.

## How I want the models to work

### Stage 1 — Custom CNN

Keep the custom AGRI-Net image backbone. Train it end to end from the first epoch. Give it a crop classification head and a condition classification head. Use the existing combined labels to derive both targets and maintain an explicit mapping of supported conditions to crops.

For each image, the CNN should produce ranked crop candidates and condition scores. The system should be able to identify a crop while remaining uncertain about its condition. When both predictions meet thresholds selected on validation data, the system can return the result directly.

### Stage 2 — Train the deviation engine on healthy and diseased images

I want the deviation engine to learn how the appearance of a crop varies across healthy leaves and supported conditions. Extract the existing image measurements, such as color, texture, and spot patterns, once per image. Build reference vectors from groups of labeled training images. A healthy tomato profile and a tomato early blight profile are examples. Start with a representative vector per crop and condition where there are enough examples to support one. Record how many examples each profile uses and which groups lack enough coverage.

Use the same feature-building code for training and live comparisons. For each candidate profile, use the measured values, the reference values, and their differences as inputs to a small trainable scorer. Train it on healthy and diseased images with comparisons such as these.

| Input | Reference profile | What the scorer should learn |
| --- | --- | --- |
| Healthy tomato | Healthy tomato | Crop and condition match |
| Tomato with early blight | Tomato early blight | Crop and condition match |
| Tomato with early blight | Healthy tomato or tomato late blight | Crop matches, condition differs |
| Tomato with early blight | Potato early blight | Crop differs despite similar symptoms |

Give the scorer separate supervision for crop match and condition match so a diseased leaf can still support the correct crop. Sample difficult incorrect references from the crops and conditions the CNN confuses. Keep the evaluated image out of any reference profile used to score it during scorer training. Use disjoint reference and scorer subsets or build profiles out of fold using training data.

## What happens when I upload an image

1. Decode the image and check whether it is usable. For unreadable files, return a clear upload error. For frames with unusable blur, lighting, or insufficient evidence of a leaf, return an uncertain result with a reason.
2. Run the CNN. If crop confidence is low, take the top few crop candidates. If crop confidence is sufficient and only the condition is uncertain, compare supported profiles within the predicted crop.
3. Compare the image measurements with the relevant healthy and diseased profiles. Combine the CNN scores with the deviation scores using a rule tuned on validation data. Let the combined evidence confirm the CNN’s prediction, revise it, or leave it unresolved. Missing reference profiles should count as missing evidence.
4. Return the crop and condition independently. If the crop is supported and the condition remains uncertain, show the crop and ask for a clearer or closer photo. If the crop is unresolved, withhold the condition. When the fallback contributes to a result, explain it in plain language using measurements the system actually computed.

## What I want the API and page to show

Keep `POST /api/predict` as the upload entry point, and define and test the updated response contract. Show the crop, condition, confidence where supported, and whether the deviation engine contributed. For example, a response might look like this. The scores below are illustrative.

```json
{
  "status": "accepted",
  "crop": {"label": "Tomato", "confidence": 0.91},
  "condition": {"label": "Early blight", "confidence": 0.84},
  "decision_source": "cnn_and_deviation",
  "message": "The combined scores support tomato early blight."
}
```

Support `accepted`, `partial`, and `unknown` outcomes. Use null for an unresolved crop or condition and allow missing confidence when it cannot be estimated. For an unknown result, the page should show the reason and next action without displaying raw disease guesses. Hold back the learned health score and per-image severity until we have independent labels to train and evaluate those outputs. Today the health target reads a feature before it is calculated, and severity comes from a class-level lookup.

## How I want you to train and evaluate it

- Split by plant, site, flight, or collection session where metadata permits. Keep near-duplicates together. Use training data for model fitting and profile construction, validation data for fusion and rejection thresholds, and held-out images for final evaluation. Document any missing provenance.
- Start with a small diagnostic training run covering multiple crops that have healthy and diseased examples. Expand coverage after verifying that each stage behaves as intended. Include healthy leaves, similar-looking conditions, and non-leaf or poor-quality images in evaluation.
- Compare CNN-only against CNN plus deviation on the same held-out images. Report crop accuracy, per-condition recall, false alarms on healthy leaves, abstention rate, and latency. Where the fallback runs, count corrected CNN errors and correct CNN predictions it overturns. Report how often the true crop is among the CNN candidates.
- Record the data split, checkpoint, reference profile version, thresholds, and metrics for each run. If the fallback fails to improve the intended decisions, report the result and keep it experimental. For discussions with my guides, document exactly how candidate comparisons and score combination work and keep the measured results with that design record.

## What I want delivered

Work from the existing code. Implement the CNN training path, reference profile generation, deviation scorer training, and the normal upload-to-result workflow. Package the model weights, label maps, reference profiles, and thresholds together so serving loads the same configuration that was evaluated. Provide reproducible commands for training, evaluation, and local serving.

Verify the cases that define the feature: CNN-only acceptance, a fallback that confirms or revises a prediction, a known crop with an unresolved condition, a rejected image with no diagnosis, and a missing reference profile. Confirm that the documented test command discovers and runs tests. Report what ran successfully and what still requires field images or further evaluation.
