# Rectangle Pose Estimation PoC

This Proof of Concept (PoC) application detects a rectangular object in a webcam feed and estimates its 3D pose (Orientation and Distance) relative to the camera. It also provides a real-time 2D top-down map of the camera's position in the object's coordinate system.

## Features

*   **Robust Detection**: Uses Adaptive Thresholding to handle varying lighting and complex backgrounds.
*   **Pose Estimation**: Computes Yaw, Pitch, Roll, and Distance using Perspective-n-Point (PnP).
*   **Real-Time 2D Mapping**: Visualizes the camera's movement relative to the target object in a top-down view.
*   **Mobile Support**: Compatible with macOS Continuity Camera for using an iPhone as a wireless webcam.

## Requirements

*   Python 3.10+
*   OpenCV (`cv2`)
*   NumPy

## Installation

1.  Create a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  Install dependencies:
    ```bash
    pip install opencv-python numpy
    ```

## Usage

Run the script providing the real-world dimensions of your target rectangular object.

### Arguments

*   `--width`: Physical width of the object (e.g., cm).
*   `--height`: Physical height of the object (e.g., cm).
*   `--cam`: (Optional) Camera Index. Default is `0`.

### Examples

**1. A4 Paper** (21.0 cm x 29.7 cm):
```bash
python rectangle_pose_estimator.py --width 21.0 --height 29.7
```

**2. MacBook Air 15 Screen** (32.6 cm x 21.1 cm):
```bash
python rectangle_pose_estimator.py --width 32.6 --height 21.1
```

**3. Using iPhone (Continuity Camera)**:
Ensure your iPhone is near your Mac, locked, and in landscape orientation. Check camera indices if unsure.
```bash
python rectangle_pose_estimator.py --width 32.6 --height 21.1 --cam 0
```

## Visualization

The application displays two main elements:
1.  **Main Feed**: Shows the detected rectangle, 3D coordinate axes (Red/Green/Blue), and numeric pose data.
2.  **Top-Down Map** (Top Right Corner):
    *   **Green Line**: Represents the target object (Screen/Paper).
    *   **Red Dot**: Represents the Camera (You).
    *   **Movement**: As you walk around the object, the Red Dot moves relative to the Green Line to verify spatial tracking.

## Technical methodology

1.  **Detection**:
    *   Converts image to grayscale and applies Gaussian Blur.
    *   Uses Adaptive Thresholding to isolate the object from texture (e.g., bedsheets).
    *   Applies Morphological Closing to fill gaps caused by obstructions (e.g., fingers).
    *   Extracts contours and filters by convexity, area, and Aspect Ratio.
2.  **Pose Estimation**:
    *   Defines a canonical 3D model of the rectangle centered at the origin.
    *   Solves the PnP problem (Perspective-n-Point) to find the rotation and translation vectors that map 3D points to 2D image coordinates.
3.  **Localization**:
    *   Inverts the pose transformation to calculate the camera's position in the world coordinate system.
    *   Projects this position onto a 2D plane for the map visualization.

## Troubleshooting

*   **No detection**: Ensure high contrast between the object and background. Check the "Debug: Edges" window; if the outline is broken, adjust lighting.
*   **Wrong Camera**: Use the `--cam` argument to switch between internal webcam and iPhone.
