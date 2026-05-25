# Development Notes

Documenting things I tried, what worked, what didn't.

## Day 1 - Getting Detection Working

Started with basic YOLOv8n inference. Out of the box it detects people fine in normal footage, but drone footage is a different beast. Most people are tiny - like 15-30px tall in a 1920x1080 frame.

**Confidence threshold experiments:**
- Default 0.25: misses most distant pedestrians
- 0.15: picks up a lot more, but also gets noise detections on tree canopies and car roofs
- 0.10: too many false positives, tracker goes haywire
- Settled on 0.15 with bbox area filtering to remove the garbage

**Bbox area filtering:**
Added min/max area thresholds. Anything under 100px^2 is almost certainly noise. Anything over 50000px^2 is probably a misdetected building or vehicle. This simple filter cleaned up a surprising number of false positives.

**Aspect ratio filter:**
Added a check that person bboxes should be taller than wide (aspect > 0.5). Was getting boxes on car rooftops that were super wide and flat. This killed those.

**Input resolution:**
Tried 1280px input hoping for better small-object detection. It helped recall slightly but FPS dropped from ~45 to ~15. Not worth it for real-time use. Might be useful for offline processing.

## Day 2 - Tracking Integration

**DeepSORT attempt (abandoned):**
First tried DeepSORT since it's the most common tracker. Problems:
- ReID features were useless for tiny person crops - every 15x30px crop looks basically identical
- The Kalman filter was fine but the appearance matching added latency for no benefit
- ID switches were frequent during camera motion

**ByteTrack:**
Switched to ByteTrack and immediately saw improvement. The two-stage association is key - low-confidence detections that DeepSORT would throw away get associated in the second pass. This matters a lot when people are far from the drone and detection confidence hovers around 0.2-0.4.

Ended up implementing it from scratch rather than using a pip package because:
1. The official ByteTrack repo is research code and hard to integrate cleanly
2. The core logic is actually pretty simple (~200 lines)
3. Wanted to understand the internals for tuning

**Tracker parameters:**
- track_thresh: 0.4 seemed good. Higher missed real tracks. Lower created noisy tracks.
- match_thresh: 0.8 for IoU matching. Tighter than usual because drone footage has less overlap.
- max_time_lost: 30 frames. Keeps tracks alive during brief occlusions.
- min_hits: 3 before a track is confirmed. Prevents single-frame noise from creating tracks.

## Day 2 (cont) - Motion Compensation

Drone camera is always moving, which kills IoU-based tracking. A person standing still appears to move 50+ pixels between frames during a pan.

**Approach 1 - Dense optical flow (Farneback):**
Too slow. ~40ms per frame. Dead on arrival for real-time.

**Approach 2 - SIFT feature matching:**
More accurate but ~15ms per frame. Borderline acceptable but wanted faster.

**Approach 3 - ORB features (current):**
Fast (~3ms), accurate enough. Match ORB features between consecutive frames, estimate affine transform with RANSAC, extract translation.

Used median smoothing over a small window to reduce noise in the motion estimate. Raw frame-to-frame estimates were jittery.

**Limitation:** Only handles translation, not rotation. estimateAffinePartial2D does handle rotation in theory, but I'm only using the translation component. Fast drone spins still break things. Would need to apply the full affine to predicted track positions to handle rotation properly.

## Day 3 - Visualization and Polish

**Trail rendering:**
Trajectory trails make it easy to see movement patterns. Fading older points looks nice and reduces visual clutter. Using the golden ratio hue trick for colors so tracks are visually distinct.

**FPS overlay:**
Rolling average over 30 frames. Instant FPS was too jumpy to be useful.

**Display resize:**
Added configurable display width. Processing at native resolution but displaying at 1280px. Saves some GPU bandwidth for the imshow call.

## Things That Surprised Me

- ByteTrack's second-stage association is genuinely useful for drone footage. It's not just a gimmick.
- Bbox area filtering removed more false positives than I expected. Tiny noise detections were the biggest source of tracker confusion.
- ORB feature matching is remarkably fast. I was expecting it to be a bottleneck.
- YOLOv8n on pretrained COCO weights works better for person detection on drone footage than I thought it would. Fine-tuning would help but the baseline is workable.

## Failed Ideas

- **Tile-based detection:** Split frame into overlapping tiles and run detection on each. Better recall for small objects but 4x slower. Shelved for now, might revisit for offline mode.
- **Track interpolation:** Fill in missing detections by interpolating bbox positions. Added complexity without much benefit because ByteTrack already handles short gaps.
- **Histogram-based appearance matching:** Tried adding simple color histograms for re-identification. Didn't help because everyone looks the same from above.
