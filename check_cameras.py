import cv2

print("Scanning for cameras...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"Camera Index {i}: AVAILABLE - Resolution {frame.shape[1]}x{frame.shape[0]}")
        else:
            print(f"Camera Index {i}: Opened but failed to read frame.")
        cap.release()
    else:
        print(f"Camera Index {i}: Not Found")
