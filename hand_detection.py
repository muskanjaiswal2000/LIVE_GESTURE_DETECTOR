import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Setup the Hand Landmarker (new way)
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'), 
    running_mode=VisionRunningMode.VIDEO,  
    num_hands=1,  # Detect 1 hand
    min_hand_detection_confidence=0.7
)

# Create the landmarker
landmarker = HandLandmarker.create_from_options(options)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't open camera!")
        break
    
    # Flip for mirror
    frame = cv2.flip(frame, 1)
    
    # Convert to MediaPipe Image format
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    
    # Get timestamp for video mode (required)
    import time
    timestamp_ms = int(time.time() * 1000)
    
    # Detect hands
    results = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    # Draw landmarks if hand detected
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            # Draw the dots and lines
            for landmark in hand_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            # Connect the points (simple lines for skeleton)
            connections = [
                (0,1),(1,2),(2,3),(3,4),  # Thumb
                (0,5),(5,6),(6,7),(7,8),  # Index
                (0,9),(9,10),(10,11),(11,12),  # Middle
                (0,13),(13,14),(14,15),(15,16),  # Ring
                (0,17),(17,18),(18,19),(19,20),  # Pinky
                (5,9),(9,13),(13,17)  # Palm
            ]
            for conn in connections:
                pt1 = (int(hand_landmarks[conn[0]].x * frame.shape[1]), int(hand_landmarks[conn[0]].y * frame.shape[0]))
                pt2 = (int(hand_landmarks[conn[1]].x * frame.shape[1]), int(hand_landmarks[conn[1]].y * frame.shape[0]))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
    
    # Show the video
    cv2.imshow('Hand Detection (New MediaPipe) - Wave your hand! Press Q to quit', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()  # Clean up
print("Hand detection stopped. Awesome!")