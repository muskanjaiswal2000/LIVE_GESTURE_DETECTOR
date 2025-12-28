import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math

# Setup models
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Gesture recognizer
gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path='gesture_recognizer.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
gesture_recognizer = GestureRecognizer.create_from_options(gesture_options)

# Hand landmarker
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(hand_options)

# Finger counting (for digits)
def count_extended_fingers(landmarks):
    wrist = landmarks[0]
    tips = [8, 12, 16, 20]  # Index to Pinky (thumb ignored unless special)
    extended_count = 0
    threshold = 0.08
    
    for tip_id in tips:
        tip = landmarks[tip_id]
        dist = math.sqrt((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)
        if dist > threshold:
            extended_count += 1
    return extended_count

# Modes
mode = 'gesture'  # Start with gesture mode
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    timestamp_ms = int(time.time() * 1000)
    
    gesture_results = gesture_recognizer.recognize_for_video(mp_image, timestamp_ms)
    hand_results = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    text = "Mode: Gesture (g) / Digit (d) - Press key to switch"
    color = (255, 255, 255)
    
    if hand_results.hand_landmarks:
        hand_landmarks = hand_results.hand_landmarks[0]
        
        # Draw skeleton always
        for landmark in hand_landmarks:
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        
        connections = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
        for conn in connections:
            pt1 = (int(hand_landmarks[conn[0]].x * frame.shape[1]), int(hand_landmarks[conn[0]].y * frame.shape[0]))
            pt2 = (int(hand_landmarks[conn[1]].x * frame.shape[1]), int(hand_landmarks[conn[1]].y * frame.shape[0]))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        if mode == 'gesture':
            if gesture_results.gestures and gesture_results.gestures[0][0].score > 0.7:
                top_gesture = gesture_results.gestures[0][0].category_name
                score = gesture_results.gestures[0][0].score
                text = f"Gesture: {top_gesture} ({score:.2f})"
                color = (0, 255, 255)
            else:
                text = "Gesture: Unknown / None"
                color = (0, 255, 255)
        
        elif mode == 'digit':
            # Priority gesture for special ones
            detected = None
            if gesture_results.gestures and gesture_results.gestures[0][0].score > 0.7:
                g = gesture_results.gestures[0][0].category_name
                if g == "Closed_Fist": detected = 0
                elif g == "Victory": detected = 2
                elif g == "Pointing_Up": detected = 1
            
            if detected is None:
                extended = count_extended_fingers(hand_landmarks)
                detected = min(extended, 5)  # Cap at 5
            
            text = f"Digit: {detected}"
            color = (255, 255, 0)
    
    # Mode indicator
    cv2.putText(frame, f"Current Mode: {mode.upper()}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(frame, text, (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
    
    cv2.imshow('Live AI Detector - Your Final Project! Press Q to quit', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('g'):
        mode = 'gesture'
    elif key == ord('d'):
        mode = 'digit'
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
gesture_recognizer.close()
landmarker.close()
print("Project complete! Well done!")