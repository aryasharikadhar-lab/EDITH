# EDITH v3: object masks and steadier tracking

Your original files are preserved. Run v3 separately; v2 still runs the same way.
V3 reuses v2's hand and optional body drawing functions by importing them.

## Start it

Open a terminal in the EDITH folder and run:

```sh
.venv/bin/python edith_detect_v3.py
```

This opens the camera with hand key points and general scissors instance
segmentation enabled. **Instance segmentation** means each detected object gets
its own colored patch following its visible shape, rather than just a rectangle.
Two scissors can have separate patches and temporary tracking numbers.
It does not reveal the hidden part of a covered object.

Hold ordinary scissors in good light, fully inside the picture, with a simple
background. New objects need repeated observations before appearing. If the
model cannot recognize the scissors, the program cannot make a reliable mask
for them. The demo model has not been evaluated on your scissors.

For another camera:

```sh
.venv/bin/python edith_detect_v3.py --source 1
```

For a lighter version:

```sh
.venv/bin/python edith_detect_v3.py --imgsz 480 --no-hands
```

The smaller input can run faster but may miss small or thin objects. The default
device is CPU for compatibility. If your PyTorch installation supports Apple's
GPU, you can also try `--device mps`. MPS performance and compatibility have not
been tested here; return to `--device cpu` if it fails.

To try another trained everyday-object class, use its actual model name:

```sh
.venv/bin/python edith_detect_v3.py --classes scissors cup bottle
```

Hands still use MediaPipe's wrist and finger points. V3 does **not** produce
individual hand masks with the default model. The optional body silhouette is
also separate from the per-object masks.

Click the camera window before using these keys:

| Key | What it does |
| --- | --- |
| T | Turn object inference off/on; restarting clears old tracks |
| M | Hide/show mask overlays; object inference continues |
| P | Turn external body joint estimates off/on |
| S | Turn the person's silhouette off/on after enabling body tracking |
| C | Hide/show detailed coordinates |
| Q / Esc | Close and release the camera |

Body tracking is optional and increases the work per picture:

```sh
.venv/bin/python edith_detect_v3.py --pose --body-silhouette
```

## What the review found and what v3 changes

| Finding in the original | Change in the new files |
| --- | --- |
| `edith_tools.py` supplies the same 0.60 cutoff before and after tracking. ByteTrack's low-score matching stage cannot see detections below that cutoff. | Feed scores down to 0.10 to association. Start new tracks only at 0.60 or above. Scores from 0.10 to 0.35 can help an already active track, but cannot start one. |
| Raw boxes and centers can jump between pictures. | Blend each current tracked box with its previous box to reduce jumps. Reset smoothing and the trail after a missing observation to avoid drawing a path through unseen movement. |
| A single prediction can appear immediately. | Require two consecutive observations returned by the tracker before displaying a new object. ByteTrack may itself require extra confirmation. This reduces brief flashes, with some added delay. |
| The object helper returns boxes, not object masks. The v2 silhouette is a person highlight. | Use a genuine YOLO11 segmentation model, with a separate current-picture binary mask for each instance. Boxes and masks are paired using the tracker-returned detection index. |
| The old helper uses class-agnostic suppression. | Use class-aware suppression and a separate association tracker per class, so an ID does not move between different model class names. Same-class ID swaps remain possible. |
| The camera is read only between inference calls. Some drivers can queue old pictures. | A camera reader keeps only the newest picture and counts pictures skipped while inference was busy. Local video files are read sequentially. |

Current tracking defaults are starting settings, not values tuned on an instrument
dataset. Lower-score matching can also follow a wrong detection. Smoothing can
lag behind fast motion. A class prediction that flickers between names may get
different IDs because association is deliberately separated by class.

Lost tracks keep their identity internally for up to 30 **processed** pictures.
They show no old mask or box while missing. Gaps longer than one second between
processed camera pictures reset association to avoid matching across long pauses.
Temporary IDs can change after occlusion, crossing, leaving the view, or restarting.

Masks are kept in original picture coordinates, including correct removal of
model input padding. Mask pixels are **not** averaged across time: averaging
moving masks would leave a colored trail. Only boxes and their center trails
are smoothed. Consequently a smoothed box can briefly lag its current mask.

## Files added

| File | Purpose |
| --- | --- |
| `edith_detect_v3.py` | New camera app, controls, display, optional hands/body, and local-video testing |
| `edith_instances.py` | Instance masks, class-aware ByteTrack association, confirmation, box smoothing, and overlays |
| `edith_capture_v3.py` | Keeps the newest camera picture instead of building a queue |
| `test_edith_v3.py` | Synthetic correctness checks for tracking, masks, model validation, and camera handling |
| `yolo11n-seg.pt` | Official pretrained YOLO11 nano segmentation weights, downloaded separately from the original box model |

The existing installed dependencies are sufficient. No original Python files,
requirements, category list, or README were edited. Models must already exist
locally when running v3. The app does not save or upload camera pictures or video.

Model download source:
[Ultralytics official release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt).
Model file SHA-256: `55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`.

## How to test

Run the code checks:

```sh
.venv/bin/python -m unittest test_edith_v3.py test_edith_tools.py
```

They check lower-score recovery, temporary ID continuity through brief occlusion,
confirmation, expiry, mask/box pairing when detection order changes, correct
image dimensions, holes in masks, class separation, model validation, newest
camera-picture selection, and camera cleanup. These are code checks, not
recognition accuracy measurements.

For a manual camera check:

1. Show one pair of scissors. Look for a colored shape, box, and ID.
2. Move it slowly, then faster. Check whether the box stays usable and how much it lags.
3. Briefly cover part of it, then uncover it. Check whether the same ID returns.
4. Remove it. Its visible box and mask should disappear on the next processed picture without a detection.
5. If available, show two scissors and cross them. Note any ID swaps rather than assuming identities are reliable.
6. Show an empty background and confusing everyday objects. Note false detections.
7. Try T and M separately. T stops object inference; M only hides mask colors.

Watch the displayed FPS (pictures processed per second), processing time, and
approximate time from camera read to preparing the display. The latter does not
include camera sensor/driver delay or actual screen refresh. Skipping pictures
prevents queue growth; it does not guarantee 30 FPS or recovery after rapid motion.

To test an existing local clip without opening a window:

```sh
.venv/bin/python edith_detect_v3.py --source /path/to/your-demo.mp4 --headless --max-frames 100
```

For consistent comparisons, run both versions with the same camera position,
objects, lighting, and motion. V3 also accepts a local clip, but v2 currently
only opens a camera. Do not treat the new segmentation model as an otherwise
identical comparison with the old detection model.

### Checks completed during implementation

- 33 automated tests passed, including all 10 original tests.
- The real segmentation model processed eight slightly shifted pictures based
  on the locally installed Ultralytics bus sample. After confirmation it returned
  three people and a bus with separate masks and consistent IDs for the remaining
  seven pictures. This is a short smoke test, not evidence of robust tracking in general.
- An eight-picture headless app run with hands, body pose, and body silhouette
  enabled completed successfully: about 8.4 FPS, with a recent median processing
  time of 105 ms on this machine. This includes other objects, not scissors, and
  excludes the interactive display and physical camera. It is not a sustained
  live-camera speed benchmark.
- The same short headless sample at input size 480 with hands/body off ran at
  about 16.2 FPS, with a recent median processing time of 53 ms. This illustrates
  the speed setting on this sample; live performance and small-tool quality
  still need testing.
- All original top-level project files were compared with hashes recorded before
  editing; their contents were unchanged.
- Physical camera behavior, instrument recognition, and live mask quality still
  need the manual check above. No surgical instrument accuracy results are claimed.

## Do you need a surgical instrument dataset?

For identifying named surgical instruments reliably, **yes: you need an
appropriately labeled surgical instrument dataset and evaluation on the tools
and conditions you intend to demonstrate**. A suitable existing dataset could
help; you do not necessarily need to collect every picture from scratch.
The included everyday-object model does not know your intended surgical
instrument categories. Renaming a knife prediction to "scalpel" does not train it.

For instrument **segmentation**, training pictures need a separate outline or
pixel mask around each visible instrument; rectangles alone do not supply the
shape labels needed for supervised mask training. Include representative lighting,
reflections, hand/glove coverage, orientations, backgrounds, multiple instruments,
empty scenes, and confusing objects. Choose the specific instrument list based on
your project question before collecting or selecting data. If you also want hand
instance masks, the dataset/model must support hands as their own instances.

Keep training, tuning, and final test examples separate by recording session or
scene. Nearby pictures from the same video should not be scattered across all
three sets. Test on examples the model has never trained on. Report mistaken
labels, missed tools, mask overlap with hand-drawn outlines, ID switches, and FPS
as separate measurements. A model score is not measured accuracy.

When an appropriate custom segmentation model is trained, v3 can load it without
code changes, using its actual class names:

```sh
.venv/bin/python edith_detect_v3.py --model /path/to/best.pt --classes "your trained class name"
```

Official references:
[YOLO11 models](https://docs.ultralytics.com/models/yolo11/),
[tracking](https://docs.ultralytics.com/modes/track/),
[instance segmentation](https://docs.ultralytics.com/tasks/segment/), and
[segmentation labels](https://docs.ultralytics.com/datasets/segment/).
