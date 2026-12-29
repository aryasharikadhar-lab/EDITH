# EDITH

EDITH is a Conrad Challenge project. The final goal is to recognize hands and surgical tools through a camera.

The current prototype detects up to two hands. It draws a green box around each hand and dots and lines along the fingers. Version 2 also supports **general scissors detection and tracking**. Surgical instrument identification is disabled because no instrument-specific accuracy results are available.

## Start version 2 with tool tracking

```sh
.venv/bin/python edith_detect_v2.py --tools
```

Hold scissors in the camera view. When the model makes a prediction above the score cutoff, EDITH draws a box, `Scissors?`, a temporary tracking number, and a short movement trail. The tool panel shows its center and box in pixels. A tracking number links detections across nearby frames; it may change after an object is hidden or leaves the view. IDs can also switch when objects cross.

Click the camera window to use these keys:

| Key | Action |
| --- | --- |
| T | Turn general scissors detection and tracking on/off |
| P | Turn external body tracking on/off |
| S | Turn silhouette highlighting on/off after enabling body tracking |
| C | Show/hide detailed hand and body coordinates |
| Q / Escape | Close the camera |

**Enabled category:** general scissors, using the existing local `yolo11n.pt` model's trained `scissors` class. `tool_categories.json` selects the allowed model class. Other object categories are filtered out. The code rejects labels that rename a trained class into a different instrument (for example, calling a knife a scalpel).

**Disabled labels:** all 15 specific surgical categories, including scalpel, forceps, clamps, retractors, needle holder, Mayo scissors, and Metzenbaum scissors. None have measured accuracy in EDITH, so their reliability cannot be ranked. Their removal does not establish that each had low accuracy; it avoids displaying unsupported instrument names. A general scissors prediction does not identify a surgical scissors subtype.

Scissors recognition is also untested on your actual instruments. Its presence in the model's trained categories does not establish performance in your demonstration. The displayed score is the model's score, not measured accuracy or a verified probability that the name is correct. The default cutoff is **0.60**; predictions below it are hidden. This is a demonstration prototype, not a clinical tool.

For a new environment, install dependencies and copy the existing local hand and object model files into the project:

```sh
.venv/bin/python -m pip install -r requirements.txt
```

Version 2 uses the existing `yolo11n.pt` file. It no longer loads the experimental YOLOE prompt model or needs CLIP/text-encoder setup. No model download occurs during webcam use. Video stays on the computer and is not saved or uploaded. If tools cannot load or inference fails, EDITH keeps hand tracking available and prints the reason in the terminal.

To adjust the minimum model score:

```sh
.venv/bin/python edith_detect_v2.py --tools --tool-confidence 0.70
```

A higher cutoff hides more guesses; it does not establish their accuracy. Testing still needs correctly labeled examples of the actual scissors, including empty scenes and confusing objects such as forceps, kept separate from any future training pictures. Surgical labels should return only after an appropriate model is trained and evaluated. No instrument accuracy measurements have been collected yet.

Code checks (these do not measure instrument accuracy):

```sh
.venv/bin/python -m unittest test_edith_tools.py
```

## Original hand and everyday-object demo

From this project's terminal, run:

```sh
.venv/bin/python edith_detect.py
```

The first run downloads a ready-trained hand model. Later runs use the saved model. The live camera pictures are processed on your computer and are not saved by the script.

Allow camera access if macOS asks. Hold your hand where the camera can see it. Click the camera window and press **Q** or **Escape** to close it.

If your camera is unavailable, close other apps using it and check **System Settings > Privacy & Security > Camera**. For another connected camera, try:

```sh
.venv/bin/python edith_detect.py --camera 1
```

To also show an everyday-object demo:

```sh
.venv/bin/python edith_detect.py --objects
```

An object name is the model's prediction and can be wrong. The everyday-object model is not a surgical-tool detector.

## How it works

The camera sends a series of pictures to a model—a program that has learned from example pictures. The hand model estimates points on the wrist and fingers. EDITH uses those points to draw the outlines you see. Testing with your intended setup, including gloves and tools covering parts of the hands, is still needed.

The code uses [Google's MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) and an optional [Ultralytics YOLO11 object detector](https://docs.ultralytics.com/models/yolo11/).
