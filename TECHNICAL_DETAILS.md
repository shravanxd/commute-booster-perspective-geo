# Technical Documentation: Rectangle Pose Estimation

This document details the mathematical and algorithmic principles used in the Rectangle Pose Estimation application.

## 1. Computer Vision Pipeline

The application processes each video frame to extract the four corner points of the target quadrilateral.

### 1.1 Pre-processing
The input frame is first converted to grayscale. To reduce noise while preserving edges, a Gaussian Blur (kernel size 7x7) is applied. This step is crucial for minimizing false edge detections in high-texture environments.

### 1.2 Adaptive Thresholding
Standard Canny edge detection relies on global gradient thresholds, which fail under uneven lighting or low contrast. This application uses Adaptive Thresholding (Gaussian C method), which calculates the threshold for a pixel based on a weighted sum of its local neighborhood (block size 91).
*   **Result**: A binary image where local variations are suppressed (e.g., bedsheet patterns) while significant boundaries (paper vs background) are highlighted.

### 1.3 Morphological Operations
Textured backgrounds or obstructions (like a finger holding the paper) can create gaps in the binary boundary. A Morphological Closing operation (Dilation followed by Erosion) with a 7x7 kernel is applied to fuse nearby white pixels, closing these gaps and ensuring a continuous contour.

### 1.4 Contour Extraction and Filtering
Contours are finding using the border following algorithm. The pipeline filters these contours to find the target:
1.  **Area Filter**: Contours smaller than 5% of the screen area are discarded.
2.  **Polygon Approximation**: The Douglas-Peucker algorithm (`approxPolyDP`) reduces the contour to a polygon. Only polygons with exactly 4 vertices are kept.
3.  **Convexity**: The shape must be convex.
4.  **Aspect Ratio**: The detected bounding box aspect ratio is compared against the known physical dimensions (allowance +/- 0.3).

The resulting 4 points are sorted in a consistent clockwise order: Top-Left, Top-Right, Bottom-Right, Bottom-Left.

## 2. Perspective Geometry and Pose Estimation

### 2.1 The PnP Problem
The interactions are modeled using the Pinhole Camera Model. The relationship between a 3D point $P_w = (X, Y, Z)^T$ in the world coordinate system and a 2D point $p = (u, v)^T$ in the image plane is given by:

$$ s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} R & t \end{bmatrix} \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix} $$

Where:
*   $s$ is a scale factor.
*   $K$ is the Camera Intrinsic Matrix containing focal lengths $(f_x, f_y)$ and principal point $(c_x, c_y)$.
*   $R$ is a 3x3 Rotation Matrix.
*   $t$ is a 3x1 Translation Vector.

We define the World Coordinate System such that the target rectangle lies on the Z=0 plane. Its corners are defined as $(0,0,0)$, $(W,0,0)$, $(W,H,0)$, and $(0,H,0)$.

The OpenCV function `solvePnP` (Solve Perspective-n-Point) utilizes the known 3D-2D point correspondences to solve for the unknown extrinsics $R$ and $t$.

### 2.2 Camera Localization
The vector $t$ represents the position of the World Origin relative to the Camera Frame. To visualize the map, we require the position of the Camera relative to the World Frame.

Let $C_c$ be the camera position in the camera frame, which is $(0,0,0)^T$.
The world-to-camera transformation is $P_c = R P_w + t$.
Substituting the camera center:
$$ 0 = R C_w + t $$
$$ -t = R C_w $$
Multiplying by $R^{-1}$ (which is equal to $R^T$ for orthogonal rotation matrices):
$$ -R^T t = R^T R C_w $$
$$ C_w = -R^T t $$

The application computes this $C_w$ vector to plot the real-time position of the camera on the 2D top-down map.
