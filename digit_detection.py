import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math

# Setup both recognizers
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Gesture for strong ones
gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path='gesture_recognizer.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
recognizer = GestureRecognizer.create_from_options(gesture_options)

# Landmarker for counting and drawing
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(hand_options)

# Improved finger counting (ignore thumb unless thumbs up)
def count_extended_fingers(landmarks):
    wrist = landmarks[0]
    tips = [4, 8, 12, 16, 20]  # Index, Middle, Ring, Pinky (skip thumb tip 4)
    extended_count = 0
    threshold = 0.08  # Stricter threshold
    
    for tip_id in tips:
        tip = landmarks[tip_id]
        dist = math.sqrt((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)
        if dist > threshold:
            extended_count += 1
    
    # Check thumb separately (only count if extended like thumbs up)
    thumb_tip = landmarks[4]
    thumb_base = landmarks[2]  # Thumb joint
    thumb_dist = math.sqrt((thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2)
    if thumb_dist > threshold * 1.5 and thumb_tip.x < thumb_base.x:  # Thumbs up condition
        extended_count += 1
    
    return extended_count

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    timestamp_ms = int(time.time() * 1000)
    
    gesture_results = recognizer.recognize_for_video(mp_image, timestamp_ms)
    hand_results = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    digit_text = "No hand"
    color = (0, 0, 255)
    
    if hand_results.hand_landmarks:
        hand_landmarks = hand_results.hand_landmarks[0]
        
        # Draw skeleton
        for landmark in hand_landmarks:
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        
        connections = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
        for conn in connections:
            pt1 = (int(hand_landmarks[conn[0]].x * frame.shape[1]), int(hand_landmarks[conn[0]].y * frame.shape[0]))
            pt2 = (int(hand_landmarks[conn[1]].x * frame.shape[1]), int(hand_landmarks[conn[1]].y * frame.shape[0]))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        # Debug: Draw red dots on tips if counted as extended
        tips = [8, 12, 16, 20]  # Index to Pinky
        wrist = hand_landmarks[0]
        for tip_id in tips:
            tip = hand_landmarks[tip_id]
            dist = math.sqrt((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)
            x = int(tip.x * frame.shape[1])
            y = int(tip.y * frame.shape[0])
            if dist > 0.08:
                cv2.circle(frame, (x, y), 7, (0, 0, 255), -1)  # Red dot if extended
        
        # Priority: Use gesture if confident
        detected_digit = None
        if gesture_results.gestures and gesture_results.gestures[0][0].score > 0.7:
            top_gesture = gesture_results.gestures[0][0].category_name
            if top_gesture == "Closed_Fist":
                detected_digit = 0
            elif top_gesture == "Pointing_Up":
                detected_digit = 1
            elif top_gesture == "Victory":
                detected_digit = 2
            elif top_gesture == "Thumb_Up":
                detected_digit = "👍 Thumbs Up"
        
        # If no strong gesture, use finger count
        if detected_digit is None:
            extended = count_extended_fingers(hand_landmarks)
            if extended == 0:
                detected_digit = 0
            elif extended == 1:
                detected_digit = 1
            elif extended == 2:
                detected_digit = 2
            elif extended == 3:
                detected_digit = 3
            elif extended == 4:
                detected_digit = 4
            elif extended >= 5:
                detected_digit = 5
        
        digit_text = f"Digit: {detected_digit}"
        color = (255, 255, 0)
    
    cv2.putText(frame, digit_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
    
    cv2.imshow('Final Digit Detection 0-5 - Check red dots! Press Q', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
recognizer.close()
landmarker.close()