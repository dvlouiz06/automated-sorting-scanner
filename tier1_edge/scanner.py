import os
import time
import cv2
import numpy as np
import requests
import onnxruntime as ort

SERVER_URL = "http://127.0.0.1:8000"  # Change to your Cloud/Server IP when deploying
LOCAL_MODEL_DIR = "tier1_edge/models"
CONFIDENCE_THRESHOLD = 0.70

os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

class EdgeScanner:
    def __init__(self):
        self.current_version = 0
        self.classes = []
        self.session = None
        self.sync_model()

    def sync_model(self):
        """Pulls the latest model version from Tier 2 if an update exists."""
        try:
            res = requests.get(f"{SERVER_URL}/model/latest", timeout=5)
            if res.status_code != 200:
                print("No model available on server yet.")
                return
            meta = res.json()
            if meta["version"] > self.current_version:
                print(f"Downloading model v{meta['version']}...")
                dl = requests.get(f"{SERVER_URL}/model/download/{meta['version']}", timeout=15)
                model_path = os.path.join(LOCAL_MODEL_DIR, meta["filename"])
                with open(model_path, "wb") as f:
                    f.write(dl.content)
                self.session = ort.InferenceSession(model_path)
                self.current_version = meta["version"]
                self.classes = meta["classes"]
                print(f"Loaded model v{self.current_version} | Classes: {self.classes}")
            else:
                print(f"Already on latest model (v{self.current_version}).")
        except Exception as e:
            print(f"Sync failed (running offline): {e}")

    def preprocess(self, frame):
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return np.expand_dims(img, axis=0)

    def predict(self, frame):
        start = time.perf_counter()
        input_tensor = self.preprocess(frame)
        logits = self.session.run(None, {"input": input_tensor})[0][0]
        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        latency_ms = (time.perf_counter() - start) * 1000

        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), latency_ms

    def send_flagged_frame(self, frame, confidence, label=None):
        _, img_encoded = cv2.imencode(".jpg", frame)
        files = {"file": ("flagged.jpg", img_encoded.tobytes(), "image/jpeg")}
        data = {"confidence": str(round(confidence, 4))}
        if label:
            data["label"] = label
        try:
            r = requests.post(f"{SERVER_URL}/ingest", files=files, data=data, timeout=5)
            print("Sent to Tier 2:", r.json())
        except Exception as e:
            print("Upload failed:", e)

    def get_roi(self, frame):
        h, w, _ = frame.shape
        size = min(h, w) // 2  # Square box in the center
        x1, y1 = (w - size) // 2, (h - size) // 2
        x2, y2 = x1 + size, y1 + size
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    def run(self):
        if self.session is None:
            print("No model loaded. Train v1 on Tier 2 first.")
            return

        cap = cv2.VideoCapture(0)
        last_flag_time = 0

        print("Controls: [s] Send & label current frame | [u] Pull latest model | [q] Quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            roi, (x1, y1, x2, y2) = self.get_roi(frame)
            label, conf, latency = self.predict(roi)
            color = (0, 255, 0) if conf >= CONFIDENCE_THRESHOLD else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Auto-flag low-confidence frames (rate-limited to 1 every 5 seconds)
            if conf < CONFIDENCE_THRESHOLD and (time.time() - last_flag_time > 5):
                self.send_flagged_frame(roi, conf)
                last_flag_time = time.time()

            # Overlay telemetry
            text = f"v{self.current_version} | {label}: {conf*100:.1f}% | {latency:.1f}ms"
            cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Tier 1 - Edge Sorting Scanner", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("u"):
                self.sync_model()
            elif key == ord("s"):
                true_label = input("Enter true label for this item (e.g., bottle/calculator/watch): ").strip()
                self.send_flagged_frame(roi, conf, label=true_label)

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    EdgeScanner().run()