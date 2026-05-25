# Ablation Notes

Quick experiments to see what each component contributes.
Tested on uav0000076_00720_v sequence from VisDrone val set.

## Confidence Threshold

| Threshold | Detections/frame (avg) | Notes |
|-----------|----------------------|-------|
| 0.30 | ~5 | misses most distant people |
| 0.25 | ~8 | default, still misses some |
| 0.20 | ~14 | decent balance |
| 0.15 | ~19 | best recall without too much noise |
| 0.10 | ~35 | too many false positives |

0.15 with area filtering was the sweet spot.

## Bbox Area Filter

| Min Area | Effect |
|----------|--------|
| 0 (off) | lots of 3x3, 5x5 noise detections |
| 50 | still some noise |
| 100 | clean, minimal real detections lost |
| 200 | starts dropping legitimate small detections |

100px^2 minimum was good enough. Might need to lower it for very high altitude footage.

## Tracker: ByteTrack vs Simple IoU

Crude comparison - counted visible ID switches manually over 200 frames:

| Tracker | ID Switches (approx) |
|---------|---------------------|
| Simple IoU (threshold=0.3) | ~25 |
| ByteTrack (default params) | ~8 |
| ByteTrack + motion comp | ~5 |

ByteTrack is clearly better. Motion compensation helps during the panning sections.

## Motion Compensation

Tested on a sequence with a steady leftward pan:

| Setting | ID Switches |
|---------|-------------|
| No compensation | ~12 |
| ORB compensation | ~5 |

Mostly helps during sustained camera movement. During hover/stationary shots the difference is negligible.

## Input Resolution

| Resolution | FPS | Detections/frame |
|-----------|-----|-----------------|
| 640 | ~42 | ~19 |
| 960 | ~25 | ~24 |
| 1280 | ~14 | ~28 |

640 is the practical choice for real-time. 1280 would be useful for offline processing where FPS doesn't matter.

## TODO

- [ ] proper MOTA/IDF1 evaluation against GT annotations
- [ ] test on more sequences with different scenarios (crowds, night, etc)
- [ ] benchmark ONNX vs pytorch inference
