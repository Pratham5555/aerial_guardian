# Aerial Guardian

Person detection and tracking from drone footage using YOLOv8n + ByteTrack.

Built this over a few days as a research-engineering exercise. The goal was a practical pipeline that works on VisDrone MOT data without needing a massive GPU or days of training.

## What it does

- Detects people in drone video using YOLOv8n (pretrained, no fine-tuning)
- Tracks them across frames with ByteTrack
- Draws trajectory trails so you can see movement patterns
- Shows FPS and active track count
- Lightweight camera motion compensation to help tracking during pans

## Setup

```bash
# install torch + torchvision with CUDA first
# (skip this if you already have torch with GPU support)
pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# then install the rest
pip install -r requirements.txt

# yolov8n weights download automatically on first run
```

**Important:** Install torch with CUDA *before* the other deps. If you let pip resolve torch on its own it pulls a CPU-only build and you'll get `torchvision::nms does not exist` errors.

Tested on Python 3.12 with a GTX 1650 laptop GPU. Should work on anything with CUDA support, but FPS will vary.

## Usage

```bash
# run on a single video
python main.py --input path/to/drone_video.mp4

# headless mode (no display window, just saves output)
python main.py --input path/to/video.mp4 --no-display

# batch process a directory
python run_video.py --input path/to/video_dir/

# process VisDrone image sequences directly
python run_video.py --input data/VisDrone2019-MOT-val/sequences/ --visdrone
```

Controls during playback:
- `q` or `ESC` - quit
- `p` - pause/resume

Output videos go to `outputs/`.

## Dataset

Using the [VisDrone MOT](https://github.com/VisDrone/VisDrone-Dataset) validation set. Download the MOT validation split and put it under `data/`:

```
data/
  VisDrone2019-MOT-val/
    sequences/
      uav0000076_00720_v/
        0000001.jpg
        ...
```

The `--visdrone` flag in `run_video.py` handles converting image sequences to video automatically.

## Architecture

```
aerial_guardian/
├── detector/           # YOLOv8n wrapper with small-object filtering
├── tracker/            # ByteTrack implementation (simplified from original repo)
├── stabilization/      # ORB-based camera motion estimation
├── visualization/      # Drawing overlays, trails, FPS counter
├── utils/              # Config loading, color generation, etc
├── configs/            # YAML config files
├── experiments/        # Ablation notes, config variations
├── main.py             # Main pipeline
├── run_video.py        # Batch processing / VisDrone helper
└── notes.md            # Development notes and observations
```

## Design Decisions

**Why YOLOv8n and not a bigger model?**
Wanted real-time performance on a laptop GPU. YOLOv8n runs at ~45fps on 640px input on my 3060. The medium model was more accurate but dropped to ~20fps which felt sluggish during development.

**Why ByteTrack over DeepSORT?**
Tried both. DeepSORT's ReID features didn't help much for tiny person blobs - from 50m altitude everyone looks the same. ByteTrack's two-stage association (high-conf match first, then low-conf second pass) was actually better at maintaining IDs for small targets.

**Why not fine-tune on VisDrone?**
Considered it, but the pretrained COCO weights already detect people reasonably well. The main challenge is the small size, which I addressed with lower confidence thresholds and bbox area filtering. Fine-tuning would help but felt like overkill for a 3-day project.

**Motion compensation approach:**
Full video stabilization felt heavy for what I needed. Instead I just estimate the global camera translation between frames using ORB features and factor that into tracking. It's not perfect - fast rotations still cause issues - but it handles steady pans well enough.

## Known Limitations

- **Fast drone rotations** cause ID switches. The ORB motion estimation handles translation fine but doesn't really deal with rotation.
- **Very distant people** (tiny blobs < 10px) are unreliable. The detector picks them up sometimes but tracking is unstable.
- **Crowded scenes** with lots of overlap still produce some ID switches. ByteTrack is better than most alternatives here but it's not magic.
- **Night/low-light** footage would need different preprocessing. Haven't tested this.
- **No re-identification** - once a track is lost, it gets a new ID. Would need an appearance model for proper ReID which adds complexity and wasn't worth it for this scope.

## Performance

On RTX 3060 laptop GPU with 640px input:

| Component | Time per frame |
|-----------|---------------|
| Detection (YOLOv8n) | ~18ms |
| Motion estimation | ~3ms |
| Tracking | ~1ms |
| Visualization | ~2ms |
| **Total** | **~24ms (~40 FPS)** |

These are rough numbers - varies with scene complexity and number of detections.

## What I'd Do With More Time

- Fine-tune YOLOv8 on VisDrone person annotations
- Add proper evaluation (MOTA, IDF1) against VisDrone ground truth
- Try ONNX/TensorRT export for better inference speed
- Experiment with tile-based detection for better small-object recall
- Add optical flow based motion compensation instead of feature matching
- Track interpolation for occluded targets

## Hardware

Developed and tested on:
- NVIDIA GTX 1650 Laptop GPU (4GB VRAM)
- i5-11300H
- 16GB RAM
- Windows 11

Total model size: YOLOv8n is ~6MB. Full environment with torch is bigger, but the model itself is tiny.
