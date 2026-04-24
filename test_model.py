import tensorflow as tf
import numpy as np
from PIL import Image
import sys

CLASSES = ["actinic keratosis", "basal cell carcinoma", "benign keratosis",
           "dermatofibroma", "melanoma", "nevus", "vascular"]
IMG_SIZE = 180

def predict_image(img_path):
    model = tf.keras.models.load_model("skin_cancer_model.keras")
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.array(img)/255.0, axis=0)
    preds = model.predict(arr)[0]
    idx = np.argmax(preds)
    print(f"\n🧪 Prediction: {CLASSES[idx]}")
    print(f"Confidence : {preds[idx]*100:.2f}%\n")
    for i, c in enumerate(CLASSES):
        print(f"  {c:25s} {preds[i]*100:6.2f}%")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    predict_image(path)