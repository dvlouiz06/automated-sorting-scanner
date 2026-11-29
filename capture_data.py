import os
import cv2

CLASS_NAME = input("Enter class name (e.g., bottle, paper, can): ").strip()
TRAIN_DIR = f"tier2_server/dataset/train/{CLASS_NAME}"
VAL_DIR = f"tier2_server/dataset/val/{CLASS_NAME}"
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0
print("Hold the object in front of the camera. Press [SPACE] to capture, [q] to quit.")
print("Capture 20 images for training, then 5 images for validation (25 total).")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.putText(frame, f"Class: {CLASS_NAME} | Captured: {count}/25", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Dataset Collector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        folder = TRAIN_DIR if count < 20 else VAL_DIR
        filepath = os.path.join(folder, f"{CLASS_NAME}_{count}.jpg")
        cv2.imwrite(filepath, frame)
        count += 1
        print(f"Saved {filepath}")
        if count >= 25:
            print("Done! Collected 20 train + 5 val images.")
            break
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()