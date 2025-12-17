#!/usr/bin/env python3
"""
Rectangle Pose Estimation PoC
=============================

This script detects a rectangular object in a webcam feed, estimates its 3D pose
(yaw, pitch, roll, distance) using perspective geometry, and visualizes the result.

Usage:
    python rectangle_pose_estimator.py --width <WIDTH_CM> --height <HEIGHT_CM> [--cam <CAMERA_ID>]

Example:
    python rectangle_pose_estimator.py --width 21.0 --height 29.7  # For A4 paper
"""

import cv2
import numpy as np
import argparse
import math

def compute_euler(R):
    """
    Computes Euler angles (yaw, pitch, roll) from a rotation matrix R.
    Returns angles in degrees.
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    
    singular = sy < 1e-6
    
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return np.degrees(np.array([x, y, z]))  # returns [pitch, yaw, roll] generally, depends on convention

def sort_corners(pts):
    """
    Sorts 4 corner points in the order: Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    Input: np.array of shape (4, 2)
    Output: np.array of shape (4, 2)
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)] # TL
    rect[2] = pts[np.argmax(s)] # BR

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # TR
    rect[3] = pts[np.argmax(diff)] # BL

    return rect

def get_camera_intrinsics(width, height):
    """
    Returns approximate camera matrix and distortion coefficients.
    For this PoC, we assume fx, fy are roughly detection width/height dependent or a fixed value (~1000).
    Ideally this comes from calibration.
    """
    focal_length = width # Approximate focal length
    center_x = width / 2
    center_y = height / 2
    
    K = np.array([
        [focal_length, 0, center_x],
        [0, focal_length, center_y],
        [0, 0, 1]
    ], dtype="double")
    
    dist_coeffs = np.zeros((4, 1)) # Assuming no distortion for simple PoC
    
    return K, dist_coeffs

def detect_rectangle(frame, target_aspect_ratio=None, debug_frame=None):
    """
    Detects the largest 4-cornered contour in the frame that matches the aspect ratio.
    Returns:
        found (bool)
        approx (np.array): The 4 corners of the quad.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Use Gaussian blur to smooth out the bedsheet pattern
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Adaptive Thresholding with a LARGE block size (91)
    # A large block size effectively ignores small local texture changes (like your bedsheet pattern)
    # and focuses on the larger boundaries (paper edge vs bedsheet).
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 91, 2)
    
    # Morphological Close to fill small gaps (and cover where your finger might break the edge)
    kernel = np.ones((7,7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Use Canny on this cleaned up binary image
    edges = cv2.Canny(thresh, 50, 150)
    
    # Dilate edges slightly to ensure connectivity
    dil_kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, dil_kernel, iterations=1)
    
    cv2.imshow("Debug: Edges", edges)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    max_area = 0
    best_poly = None
    
    image_area = frame.shape[0] * frame.shape[1]
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (image_area * 0.05): # Increased to 5% to ignore small clutter
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            if len(approx) == 4:
                if cv2.isContourConvex(approx):
                    
                    # Aspect Ratio Check
                    if target_aspect_ratio:
                        pts = approx.reshape(4, 2)
                        
                        # Sort to find width/height in image space
                        # This is an approximation. We need 3D rect for perfect check, 
                        # but 2D bounding rect is a good first pass heuristic.
                        x, y, w, h = cv2.boundingRect(approx)
                        ar = float(w) / h
                        
                        # We don't know if paper is portrait or landscape in image
                        # So we check both match possibilities
                        match1 = abs(ar - target_aspect_ratio) < 0.3
                        match2 = abs(ar - (1/target_aspect_ratio)) < 0.3
                        
                        if not (match1 or match2):
                            if debug_frame is not None:
                                cv2.drawContours(debug_frame, [approx], -1, (0, 0, 255), 2) # Rejected (Red)
                            continue # Skip this contour
                    
                    # If we passed check
                    if area > max_area:
                        max_area = area
                        best_poly = approx.reshape(4, 2)
                else:
                    if debug_frame is not None:
                        cv2.drawContours(debug_frame, [approx], -1, (0, 0, 255), 2) # Rejected (Red)
            else:
                 if debug_frame is not None and len(approx) < 8: # Draw somewhat poly shapes
                    cv2.drawContours(debug_frame, [approx], -1, (0, 255, 255), 1) # Rejected (Yellow - not 4 corners)

    return (best_poly is not None), best_poly

def draw_pose_info(img, rvec, tvec, K, dist_coeffs, rect_width, rect_height):
    """
    Draws the object pose (axes) and 3D wireframe on the image.
    """
    # 3D Axes points
    axis_length = min(rect_width, rect_height) / 2.0
    axis_points = np.float32([
        [0, 0, 0],          # Origin
        [axis_length, 0, 0], # X
        [0, axis_length, 0], # Y
        [0, 0, -axis_length] # Z (pointing towards camera usually, but here Negative Z is "up" out of page in some conventions, let's stick to standard right hand rule)
    ]).reshape(-1, 3)
    
    # Project Axes
    imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, K, dist_coeffs)
    
    origin = tuple(imgpts[0].ravel().astype(int))
    pt_x = tuple(imgpts[1].ravel().astype(int))
    pt_y = tuple(imgpts[2].ravel().astype(int))
    pt_z = tuple(imgpts[3].ravel().astype(int))

    # Draw Axes: X=Red, Y=Green, Z=Blue
    cv2.line(img, origin, pt_x, (0, 0, 255), 3) # X - Red
    cv2.line(img, origin, pt_y, (0, 255, 0), 3) # Y - Green
    cv2.line(img, origin, pt_z, (255, 0, 0), 3) # Z - Blue

    # Draw 3D Box Wireframe (optional visual aid)
    box_pts_3d = np.float32([
        [0, 0, 0], [rect_width, 0, 0], [rect_width, rect_height, 0], [0, rect_height, 0], # Base
        [0, 0, -axis_length], [rect_width, 0, -axis_length], [rect_width, rect_height, -axis_length], [0, rect_height, -axis_length] # Top
    ])
    
    # Just draw the base rectangle re-projection to verify solvePnP accuracy
    base_pts_img, _ = cv2.projectPoints(np.float32([
        [0, 0, 0], [rect_width, 0, 0], [rect_width, rect_height, 0], [0, rect_height, 0]
    ]), rvec, tvec, K, dist_coeffs)
    
    base_pts_img = base_pts_img.astype(int)
    # Draw contour of reprojected base
    for i in range(4):
        p1 = tuple(base_pts_img[i].ravel())
        p2 = tuple(base_pts_img[(i+1)%4].ravel())
        cv2.line(img, p1, p2, (0, 255, 255), 2) # Yellow wireframe for base


def compute_camera_world_pos(rvec, tvec):
    """
    Computes the camera's 3D position in the World Coordinate System (Object Frame).
    C = -R^T * t
    """
    R, _ = cv2.Rodrigues(rvec)
    R_inv = R.T
    cam_world_pos = -R_inv @ tvec
    return cam_world_pos.flatten() # [x, y, z]

def draw_top_down_map(frame, cam_pos, obj_width, map_size=200):
    """
    Draws a Top-Down (Bird's Eye) view of the scene.
    X-axis: Horizontal movement (Left/Right)
    Z-axis: Depth (Near/Far)
    """
    # Map configuration
    scale = 3.0 # Pixels per cm (adjust based on expected range)
    center_x = map_size // 2
    bottom_margin = 30
    
    # Create map background (semi-transparent dark)
    map_img = np.zeros((map_size, map_size, 3), dtype=np.uint8)
    cv2.rectangle(map_img, (0, 0), (map_size, map_size), (30, 30, 30), -1)
    
    # Draw Object (The MacBook Screen)
    # The object is at Z=0. We center it on the X-axis.
    # In world coords, Object is from X=0 to X=obj_width.
    # Let's center the world coords relative to the map center.
    
    # World Point (0,0) -> Map Point (Offset X, Offset Y)
    # We want the Object Center (obj_width/2, 0) to be at (map_center_x, map_bottom - margin)
    
    # Transform World X, Z to Map U, V
    def world_to_map(wx, wz):
        # Shift X so (obj_width/2) is at center
        rel_x = wx - (obj_width / 2.0)
        u = int(center_x + (rel_x * scale))
        
        # Z grows upwards in world? No, Z is depth away from screen.
        # In map, we want "Screen" at bottom, and "Camera" above it (or vice versa).
        # Standard: Z points OUT of the screen. So positive Z is "down" the map (closer to viewer) 
        # or "up" the map (Bird's eye looking forward).
        # Let's put Screen at Bottom (Z=0) and Camera moves UP as Z increases? 
        # Actually usually maps show "Forward" as UP. But here "Forward" is into the screen. 
        # The Camera is "Behind" the screen? No, looking AT the screen.
        # Let's simply draw: Screen at Bottom. Camera at Z distance ABOVE it.
        v = int((map_size - bottom_margin) - (wz * scale))
        return (u, v)

    # Draw Screen Line
    p1 = world_to_map(0, 0) # Top-Left of screen (in 2D top down, this is Left edge)
    p2 = world_to_map(obj_width, 0) # Top-Right of screen (Right edge)
    cv2.line(map_img, p1, p2, (0, 255, 0), 4) # Green line for screen
    cv2.putText(map_img, "Screen", (center_x - 20, map_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # Draw Camera
    cam_x, cam_y, cam_z = cam_pos
    cam_u, cam_v = world_to_map(cam_x, cam_z)
    
    # Clamp to map bounds to prevent crashing
    cam_u = np.clip(cam_u, 0, map_size)
    cam_v = np.clip(cam_v, 0, map_size)
    
    # Draw Camera Dot
    cv2.circle(map_img, (cam_u, cam_v), 6, (0, 0, 255), -1) # Red dot for You
    
    # Draw field of view or direction (optional, simple line to origin)
    screen_center_map = world_to_map(obj_width/2, 0)
    cv2.arrowedLine(map_img, (cam_u, cam_v), screen_center_map, (0, 0, 100), 1)

    # Grid lines (optional)
    for i in range(0, 100, 10): # Every 10cm
        _, v = world_to_map(0, i)
        cv2.line(map_img, (0, v), (map_size, v), (50, 50, 50), 1)

    # Overlay on frame
    h, w, _ = frame.shape
    # Put map in top-right corner
    frame[10:10+map_size, w-10-map_size:w-10] = map_img


def main():
    parser = argparse.ArgumentParser(description="Rectangle Pose Estimation PoC")
    parser.add_argument("--width", type=float, required=True, help="Real world width of the object (e.g., cm)")
    parser.add_argument("--height", type=float, required=True, help="Real world height of the object (e.g., cm)")
    parser.add_argument("--cam", type=int, default=0, help="Camera ID (default 0)")
    args = parser.parse_args()

    obj_width = args.width
    obj_height = args.height

    # Define real-world object points (Z=0)
    # Order: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    object_points_3d = np.array([
        [0, 0, 0],
        [obj_width, 0, 0],
        [obj_width, obj_height, 0],
        [0, obj_height, 0]
    ], dtype="double")

    cap = cv2.VideoCapture(args.cam)
    
     # --- Wait for camera warm up ---
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    # Try multiple times to read a frame
    for _ in range(10):
        ret, frame = cap.read()
        if ret:
            break
        cv2.waitKey(100)
        
    if not ret:
        print("Error: Could not read frame.")
        return

    h, w = frame.shape[:2]
    K, dist_coeffs = get_camera_intrinsics(w, h)
    
    print("Camera Matrix K:\n", K)
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pass the frame as debug_frame to draw rejected contours on it directly (or use a copy)
        debug_vis = frame.copy()
        target_ar = obj_width / obj_height
        found, corners = detect_rectangle(frame, target_aspect_ratio=target_ar, debug_frame=debug_vis)
        
        # Show the debug visualization window with rejected candidates
        cv2.imshow("Debug: Rejected Candidates", debug_vis)

        if found:
            # Sort corners to match object_points_3d order
            corners_sorted = sort_corners(corners)
            
            # Solve PnP
            # We use image points (2D) and object points (3D) to find rvec and tvec
            success, rvec, tvec = cv2.solvePnP(object_points_3d, corners_sorted, K, dist_coeffs)
            
            if success:
                # Draw the detected rectangle
                cv2.polylines(frame, [corners_sorted.astype(int)], True, (0, 255, 0), 2)
                
                # Draw Pose
                draw_pose_info(frame, rvec, tvec, K, dist_coeffs, obj_width, obj_height)

                # Compute Metrics
                rotation_matrix, _ = cv2.Rodrigues(rvec)
                pitch, yaw, roll = compute_euler(rotation_matrix)
                # distance = np.linalg.norm(tvec) # This is distance from Origin(0,0,0) to Camera
                
                # Compute Camera World Position
                cam_world_pos = compute_camera_world_pos(rvec, tvec)
                cam_x, cam_y, cam_z = cam_world_pos
                distance = np.sqrt(cam_x**2 + cam_y**2 + cam_z**2) # Euclidean dist

                # Display Text
                info_text = [
                    f"Dist: {distance:.2f} units",
                    f"Pos: X={cam_x:.1f} Y={cam_y:.1f} Z={cam_z:.1f}",
                    f"Yaw: {yaw:.1f}",
                ]
                
                for i, line in enumerate(info_text):
                    cv2.putText(frame, line, (10, 30 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Draw Top-Down Map
                draw_top_down_map(frame, cam_world_pos, obj_width)
        
        cv2.imshow("Same Scale Pose Estimation", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
