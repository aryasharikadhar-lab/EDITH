hw# How EDITH v2 works

This flowchart follows `edith_detect_v2.py` and its helper, `edith_tools.py`.
A frame is one picture from the camera. EDITH repeats the steps for each new picture.

```mermaid
flowchart TD
    A([Start EDITH]) --> B[Load local hand model and open camera]
    B --> C[Read a camera frame]
    C --> D[Prepare colors and a mirrored view]
    D --> E[Find up to two hands and their key points]
    E --> F{Body tracking enabled?}
    F -- Yes --> G[Estimate body joint positions using the original view]
    G --> H[Add silhouette highlight if enabled]
    F -- No --> I{Scissors tracking enabled?}
    H --> I
    I -- Yes --> J[Predict general scissors boxes and track temporary IDs]
    I -- No --> K[Combine results into the mirrored display]
    J --> K
    K --> L[Show points, boxes, coordinates and frame rate]
    L --> M{Quit requested or window closed?}
    M -- No --> N[Apply any keyboard toggles]
    N --> C
    M -- Yes --> O[Release camera and close detectors and window]
    O --> P([End])
```

## Reading the diagram

- Hand detection runs by default. Body and scissors tracking start off unless enabled with startup flags.
- **T** toggles scissors tracking; **P** toggles body tracking; **S** toggles silhouette highlighting when body tracking is on; **C** shows or hides coordinate details.
- **Q**, **Esc**, or closing the window ends the loop. Errors also trigger cleanup; optional detector failures can leave hand detection running.
- Body positions are estimates of external joints. Scissors predictions use a general object model; this is not validated identification of specific surgical instruments.
- The diagram summarizes the normal run. The code also checks for missing models and camera errors.
- EDITH v2 processes video locally and does not save the video.

Only this documentation file was added to create the diagram; no application code was edited.
