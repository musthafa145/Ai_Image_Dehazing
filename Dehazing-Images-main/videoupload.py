import cv2
import numpy as np

def dehaze_image(image, omega=0.78, t0=0.01):
    dark_channel = cv2.ximgproc.createFastGlobalSmootherFilter(image, 10, 0.05)
    dark_channel = dark_channel.filter(image)
    atmospheric_light = np.percentile(image, 90, axis=(0, 1))
    transmission = 1 - omega * dark_channel / atmospheric_light
    transmission[transmission < t0] = t0
    dehazed_channels = []
    for i in range(3):
        dehazed_channel = ((image[:, :, i].astype(np.float32) - atmospheric_light[i]) / transmission[:, :, 0]) + atmospheric_light[i]
        dehazed_channels.append(dehazed_channel)
    dehazed_image = np.stack(dehazed_channels, axis=-1)
    dehazed_image = np.clip(dehazed_image, 0, 255).astype(np.uint8)
    return dehazed_image

# Open the video file or stream (e.g., video.mp4 or a webcam index like 0)
video_path = "WhatsApp Video 2025-03-16 at 09.08.49.mp4"  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Check if the video was successfully opened
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    # Read a frame from the video
    ret, frame = cap.read()

    # If we have a valid frame, display it
    if ret:
        img=dehaze_image(frame)
        # img.resize((700,800))
        cv2.imshow('Video Frame', img)

        # Break the loop if the 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        print("Error: Could not read frame.")
        break

# Release the video capture object and close any open windows
cap.release()
cv2.destroyAllWindows()
