# Hand silhouettes: corrected version

Stop the older EDITH run with **Q** in its camera window, or **Control+C** in
its terminal. Then start the new version:

```sh
.venv/bin/python edith_detect_v4.py
```

V4 highlights each hand's predicted pixels in color. It does not draw hand
rectangles or finger lines. The default is hands only; press **T** to also enable
general scissors masks. **M** hides/shows the colored masks, and **Q** closes.
For a different camera, add `--source 1`.

The display always has the same 640-by-560 dimensions. It is created once and
kept open until you close it. V3's sidebar grew and shrank with the detection
count, which could cause the window resizing you reported. V4 removes that
variable-size sidebar. Physical-camera flicker still needs a check on your Mac.

V3's real segmentation only applied to its selected object classes, such as
scissors; its hands still used the older points-and-box drawing. V4 adds a
model trained specifically on hands. MediaPipe points locate a padded crop,
then the hand segmentation model predicts which pixels belong to a hand.
Those points are never joined into a filled shape to stand in for segmentation.
If the model returns no confident mask, no hand shape is drawn.

All pre-existing project files, including v3, were left unchanged. New files:

- `edith_detect_v4.py`: the fixed-size camera app.
- `edith_hand_masks.py`: hand-specific model inference and pixel mask overlay.
- `models/hand-segmentation.onnx`: the added hand segmentation model.
- `requirements_v4.txt`: adds ONNX Runtime without editing original requirements.
- `test_edith_v4.py`: mask and window behavior tests.

ONNX Runtime is already installed in this project's `.venv`. For a new environment:

```sh
.venv/bin/python -m pip install -r requirements_v4.txt
```

To run all code checks:

```sh
.venv/bin/python -m unittest test_edith_v4.py test_edith_v3.py test_edith_tools.py
```

During implementation, all 44 checks passed. On Google's sample hand photo, the
real models located two hands and produced two separate hand-shaped masks.
A short local video test also checked that the app could process hand masks
with optional scissors inference enabled. The GUI calls were tested with
stand-ins, including verifying that the window was created only once and every
displayed picture had the same dimensions. No live camera GUI test was run.

These checks do not establish accuracy on your hands, gloves, lighting, or
surgical instruments. This is a general hand model, not an evaluated surgical
hand/tool system. It can miss hands, include incorrect pixels, or flicker when
the underlying predictions change. It cannot recover pixels behind an object.
The earlier guide's surgical instrument dataset advice still applies.

The app uses local models and does not record or upload camera images.

## Model source

Hand model: [NightingaleCen/YOLO26m-seg-hand](https://huggingface.co/NightingaleCen/YOLO26m-seg-hand),
ONNX file from revision `4d7f886`. The model identifies its trained class as
`hand`. Its license is AGPL-3.0. It is a third-party pretrained model, not a model
trained or independently evaluated by EDITH.

Downloaded file SHA-256, checked against the publisher's file page:
`c47fcf7bb66028003ffd828f746d83798f12037882701da5f61be0a90ed91b5f`.

Test photo: [Google MediaPipe hand sample](https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg).
