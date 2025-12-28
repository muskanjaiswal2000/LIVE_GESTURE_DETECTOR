import cv2

# Open the webcam (0 means default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Can't open camera!")
        break
    
    # Show the video
    cv2.imshow('My Webcam Test - Press Q to quit', frame)
    
    # Press 'q' on keyboard to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
print("Webcam closed. Test complete!")