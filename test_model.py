import tensorflow as tf
import numpy as np
from PIL import Image
import sys

CLASSES = ["actinic keratosis", "basal cell carcinoma", "benign keratosis",
           "dermatofibroma", "melanoma", "nevus", "vascular"]


def resolve_image_size(model):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) >= 3 and input_shape[1] and input_shape[2]:
        return int(input_shape[1]), int(input_shape[2])
    return 224, 224

def predict_image(img_path):
    model = tf.keras.models.load_model("skin_cancer_model2.keras")
    img_size = resolve_image_size(model)
    img = Image.open(img_path).convert("RGB").resize(img_size)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    preds = model.predict(arr)[0]
    idx = np.argmax(preds)
    print(f"\n🧪 Prediction: {CLASSES[idx]}")
    print(f"Confidence : {preds[idx]*100:.2f}%\n")
    for i, c in enumerate(CLASSES):
        print(f"  {c:25s} {preds[i]*100:6.2f}%")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    predict_image(path)