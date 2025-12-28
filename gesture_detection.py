import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# Setup Gesture Recognizer
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path='gesture_recognizer.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

recognizer = GestureRecognizer.create_from_options(options)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror effect
    
    # Convert to MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    
    # Timestamp for video
    timestamp_ms = int(time.time() * 1000)
    
    # Recognize gesture
    results = recognizer.recognize_for_video(mp_image, timestamp_ms)
    
    gesture_text = "No gesture"
    if results.gestures:
        top_gesture = results.gestures[0][0]  # First hand, top gesture
        gesture_text = f"{top_gesture.category_name} ({top_gesture.score:.2f})"
    
    # Draw hand landmarks
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            # Connections
            connections = [
                (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
                (0,9),(9,10),(10,11),(11,12), (0,13),(13,14),(14,15),(15,16),
                (0,17),(17,18),(18,19),(19,20), (5,9),(9,13),(13,17)
            ]
            for conn in connections:
                pt1 = (int(hand_landmarks[conn[0]].x * frame.shape[1]), int(hand_landmarks[conn[0]].y * frame.shape[0]))
                pt2 = (int(hand_landmarks[conn[1]].x * frame.shape[1]), int(hand_landmarks[conn[1]].y * frame.shape[0]))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
    
    # Show gesture text
    cv2.putText(frame, gesture_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    
    cv2.imshow('Gesture Detection - Try Thumbs Up! Press Q to quit', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
recognizer.close()
print("Gesture detection stopped!")