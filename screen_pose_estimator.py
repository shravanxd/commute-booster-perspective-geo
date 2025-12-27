#!/usr/bin/env python3
"""
Screen Pose Estimator (WhatsApp Wrapper)
========================================

Captures a specific area of the screen (e.g., a WhatsApp Video Call window)
and performs Rectangle Pose Estimation on it.

Usage:
    python screen_pose_estimator.py --width 32.6 --height 21.1

Instructions:
1. Run the script.
2. A screenshot of your entire screen will appear.
3. Use your mouse to DRAW A BOX around the WhatsApp video feed.
4. Press ENTER or SPACE to confirm.
5. The tracking will start in a new window.
"""

import cv2
import numpy as np
import argparse
import mss
import time

# Import shared logic derived from our main script
# We assume rectangle_pose_estimator.py is in the same folder
from rectangle_pose_estimator import (
    detect_rectangle, 
    sort_corners, 
    get_camera_intrinsics,
    draw_pose_info, 
    compute_euler, 
    compute_camera_world_pos,
    draw_top_down_map
)

def select_screen_region():
    """
    Takes a full screenshot and lets user select ROI.
    """
    with mss.mss() as sct:
        # Get information of monitor 1
        monitor = sct.monitors[1] # 0 is all, 1 is primary
        
        # Grab the data
        sct_img = sct.grab(monitor)
        
        # Convert to numpy array
        img = np.array(sct_img)
        # Convert BGRA to BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        # Create a window to select ROI
        print(">> Check the 'Select Region' window!")
        print(">> Draw a box around your WhatsApp Video Call.")
        print(">> Press ENTER or SPACE to start tracking.")
        
        rect = cv2.selectROI("Select Region to Track (Press Enter)", img, showCrosshair=True)
        cv2.destroyWindow("Select Region to Track (Press Enter)")
        
        # rect is (x, y, w, h) relative to monitor
        # Adjust for likely retina display scaling if needed? 
        # mss usually grabs physical pixels. cv2 displays physical pixels. Should be 1:1.
        
        # Monitor offset
        top = monitor["top"] + int(rect[1])
        left = monitor["left"] + int(rect[0])
        width = int(rect[2])
        height = int(rect[3])
        
        return {"top": top, "left": left, "width": width, "height": height}

def main():
    parser = argparse.ArgumentParser(description="Screen Pose Estimation (WhatsApp Wrapper)")
    parser.add_argument("--width", type=float, required=True, help="Real world width of the object (e.g., cm)")
    parser.add_argument("--height", type=float, required=True, help="Real world height of the object (e.g., cm)")
    args = parser.parse_args()

    obj_width = args.width
    obj_height = args.height

    # 1. Select Region
    try:
        bbox = select_screen_region()
    except Exception as e:
        print(f"Error initializing screen capture: {e}")
        print("Make sure you gave Terminal 'Screen Recording' permission in System Settings.")
        return

    if bbox["width"] == 0 or bbox["height"] == 0:
        print("No region selected. Exiting.")
        return

    print(f"Tracking Region: {bbox}")

    # 3D Object Points
    object_points_3d = np.array([
        [0, 0, 0],
        [obj_width, 0, 0],
        [obj_width, obj_height, 0],
        [0, obj_height, 0]
    ], dtype="double")
    
    # Intrinsics (Approximate based on the CAPTURED REGION size)
    # Note: If the user resizes the WhatsApp window, they must restart execution 
    # because K depends on resolution.
    K, dist_coeffs = get_camera_intrinsics(bbox["width"], bbox["height"])

    print("Press 'q' to quit.")

    with mss.mss() as sct:
        while True:
            # Capture
            start_time = time.time()
            img = np.array(sct.grab(bbox))
            frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            # Use a COPY for visualization so we don't mess up clean image data if we reused it?
            # Actually we draw on 'frame' to show the user.
            
            # --- Detection Logic (SAME as original) ---
            debug_vis = frame.copy()
            target_ar = obj_width / obj_height
            found, corners = detect_rectangle(frame, target_aspect_ratio=target_ar, debug_frame=debug_vis)
            
            # Show Debug
            cv2.imshow("Debug: Rejected Candidates", debug_vis)
            
            if found:
                corners_sorted = sort_corners(corners)
                success, rvec, tvec = cv2.solvePnP(object_points_3d, corners_sorted, K, dist_coeffs)
                
                if success:
                    cv2.polylines(frame, [corners_sorted.astype(int)], True, (0, 255, 0), 2)
                    draw_pose_info(frame, rvec, tvec, K, dist_coeffs, obj_width, obj_height)
                    
                    rotation_matrix, _ = cv2.Rodrigues(rvec)
                    pitch, yaw, roll = compute_euler(rotation_matrix)
                    
                    cam_world_pos = compute_camera_world_pos(rvec, tvec)
                    cam_x, cam_y, cam_z = cam_world_pos
                    distance = np.sqrt(cam_x**2 + cam_y**2 + cam_z**2)

                    info_text = [
                        f"Dist: {distance:.2f}",
                        f"X:{cam_x:.0f} Y:{cam_y:.0f} Z:{cam_z:.0f}",
                        f"Yaw: {yaw:.0f}"
                    ]
                    for i, line in enumerate(info_text):
                        cv2.putText(frame, line, (10, 30 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    draw_top_down_map(frame, cam_world_pos, obj_width)
            
            
            # Show Result
            cv2.imshow("Screen Tracker", frame)
            
            # FPS Limiter (optional) / Quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
