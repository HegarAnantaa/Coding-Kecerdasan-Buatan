import os
import io
import traceback
import numpy as np
from PIL import Image
import joblib
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras import layers
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

MODEL_DIR = os.path.join(os.path.dirname(__file__),
                         'drive-download-20260606T070114Z-3-001')
FEATURE_PATH = os.path.join(MODEL_DIR, 'ResNet50_feature_extractor.keras')
MODEL_PATH = os.path.join(MODEL_DIR, 'ResNet50_rice10_best.keras')
SVM_PATH = os.path.join(MODEL_DIR, 'ResNet50_rice10_svm.joblib')

IMG_SIZE = 224

feature_extractor = None
svm_model = None
class_names = []


def load_feature_extractor():
    if os.path.exists(FEATURE_PATH):
        return tf.keras.models.load_model(FEATURE_PATH)

    original_init = layers.Dense.__init__
    def patched_init(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        original_init(self, *args, **kwargs)
    layers.Dense.__init__ = patched_init

    model = tf.keras.models.load_model(MODEL_PATH)
    layers.Dense.__init__ = original_init

    feat = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer('feature_layer').output
    )
    feat.save(FEATURE_PATH)
    return feat


CLASS_MAP = [
    "bacterial leaf blight",
    "brown spot",
    "healthy",
    "leaf blast",
    "leaf scald",
    "narrow brown spot",
    "neck blast",
    "rice hispa",
    "sheath blight",
    "tungro",
]

def load_models():
    global feature_extractor, svm_model, class_names
    feature_extractor = load_feature_extractor()
    svm_model = joblib.load(SVM_PATH)
    class_names = CLASS_MAP[:]


def predict_disease(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
    x = preprocess_input(img_array)
    features = feature_extractor.predict(x, verbose=0)

    pred_proba = svm_model.predict_proba(features)[0]
    pred_proba = [float(p) for p in pred_proba]

    idx = int(np.argmax(pred_proba))
    confidence = round(pred_proba[idx] * 100, 2)

    all_probs = {str(name): pred_proba[i] for i, name in enumerate(class_names)}
    all_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))

    return {
        'prediction': str(class_names[idx]),
        'confidence': confidence,
        'probabilities': all_probs
    }


with app.app_context():
    load_models()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diupload'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'}), 400
    try:
        result = predict_disease(file.read())
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/classes')
def get_classes():
    return jsonify({'classes': class_names})


@app.route('/debug/model')
def debug_model():
    try:
        return jsonify({
            'input_shape': list(feature_extractor.input_shape),
            'output_shape': list(feature_extractor.output_shape),
            'classes': class_names,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
