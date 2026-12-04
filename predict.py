import sys
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "balanced_130k_detector.keras"
IMG_SIZE = 384

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def extract_face(img_path, target_size=384):
  bgr = cv2.imread(img_path)
  if bgr is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

  faces = face_cascade.detectMultiScale(
      gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
  )
  h, w, _ = rgb.shape

  if len(faces) > 0:
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    pad_x, pad_y = int(fw * 0.25), int(fh * 0.25)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
    cropped = rgb[y1:y2, x1:x2]
    status = "Face Detected & Cropped"
  else:
    cropped = rgb
    status = "Full Image Used"

  resized = cv2.resize(cropped, (target_size, target_size))
  return resized.astype(np.float32), status


def main():
  if len(sys.argv) < 2:
    print("Usage: python predict.py <path_to_image>")
    sys.exit(1)

  img_path = sys.argv[1]
  model = tf.keras.models.load_model(MODEL_PATH)

  processed_img, status = extract_face(img_path, IMG_SIZE)
  img_batch = np.expand_dims(processed_img, axis=0)

  # Test-Time Augmentation (Original + Horizontal Flip)
  pred_orig = model.predict(img_batch, verbose=0)[0][0]
  pred_flip = model.predict(tf.image.flip_left_right(img_batch), verbose=0)[0][0]
  ai_prob = float((pred_orig + pred_flip) / 2.0)
  real_prob = 1.0 - ai_prob

  verdict = "FAKE / AI-GENERATED" if ai_prob >= 0.5 else "REAL HUMAN"
  confidence = (ai_prob if ai_prob >= 0.5 else real_prob) * 100

  print("=" * 45)
  print(f"Image:       {img_path} ({status})")
  print(f"Verdict:     {verdict}")
  print(f"Confidence:  {confidence:.2f}%")
  print(f"Breakdown -> Real: {real_prob*100:.1f}% | AI: {ai_prob*100:.1f}%")
  print("=" * 45)


if __name__ == "__main__":
  main()
