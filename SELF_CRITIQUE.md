# Self-Critique: Why I Built It This Way, and How It Could Be Better

## Why a from-scratch custom CNN (AGRI-Net) instead of transfer learning
The model is being patented as a custom architecture specific to this project, so
ImageNet-pretrained backbones are excluded. I ported and retained the AGRINet design
(SE/depthwise DFBlocks + CBAM + transformer) and wired it to the 78-dim deviation branch
and the multi-task heads. Trade-off: no ImageNet prior, so it needs more data and epochs
to reach v1's 98%. The confidence gate + leaf-likeness check compensate so a non-leaf
(e.g. a face) is reported as UNKNOWN rather than a disease. With a GPU and full training
(40+ epochs, augmentation) the custom net should reach usable accuracy; the architecture
is fixed and patentable.

## Why I kept the deviation branch
The hybrid idea (image + 78-dim leaf parameters) is the user's stated goal. I kept it
and wired it into training and inference so cause/severity/health actually use it.
Weakness: the 26 parameters are hand-engineered OpenCV features; a learned feature
extractor would likely be stronger. Also baselines are per-crop means, smoothing
within-crop variation.

## Why the OOD gate uses a confidence threshold + green fraction
Simple, dependency-free, and prevents the "friend's face -> diseased crop" failure mode.
Weakness: a softmax threshold is not a true OOD detector; a face could still produce
high confidence on some class. Better: add a binary leaf/non-leaf classifier or an
energy-based OOD score, and calibrate the threshold on a held-out OOD set.

## Why numpy/cv2 instead of PIL/torchvision transforms
This environment lacks PIL for the 3.12 runtime. Using cv2 keeps everything runnable here.
Weakness: losing torchvision's augmentation quality. With PIL available, switch back to
torchvision transforms for stronger augmentation.

## Why a single FastAPI app with lifespan
Eliminates the v1/v2 duplicate-app confusion and silent load failures. /health lets the
frontend and operators verify state. Weakness: model loading is synchronous in lifespan;
for very large models, add a background load with a readiness probe.

## Ways to improve chances of the project working
1. Train on a GPU with the custom AGRI-Net for 40+ epochs; the code path is ready.
2. Add a real evaluation script reporting per-class recall and confusion matrix on the
   held-out test set, and gate releases on thresholds.
3. Add a true OOD detector and calibrate thresholds on non-leaf images.
4. Replace hand-engineered 26 params with a small learned encoder or backbone features.
5. Add integration tests that start the server and hit /api/predict with real images.
6. Pin dependencies and ship a Dockerfile for reproducible environments.
7. Fix the Strawberry___Leaf_scorch cause/severity labels in cause_map/severity_map.