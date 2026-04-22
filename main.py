import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'model.joblib'
DATASET_ROOT = BASE_DIR / 'Brain Tumor MRI Dataset'
UPLOAD_FOLDER = BASE_DIR / 'uploads'
CLASS_LABELS = ['pituitary', 'glioma', 'notumor', 'meningioma']
IMAGE_SIZE = (64, 64)

app = Flask(__name__, template_folder=str(BASE_DIR))
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
UPLOAD_FOLDER.mkdir(exist_ok=True)


def extract_features(image_path: str) -> np.ndarray:
    with Image.open(image_path).convert('L') as img:
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        pixels = np.asarray(img, dtype=np.float32).flatten() / 255.0
    return pixels


def train_model() -> None:
    X, y = [], []
    for label_idx, label in enumerate(CLASS_LABELS):
        class_dir = DATASET_ROOT / 'Training' / label
        if not class_dir.exists():
            continue
        for image_path in class_dir.glob('*'):
            if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp'}:
                continue
            X.append(extract_features(str(image_path)))
            y.append(label_idx)

    if not X:
        raise FileNotFoundError('No training images were found.')

    X = np.vstack(X)
    y = np.array(y)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, solver='lbfgs'))
    model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)


def load_model():
    if not MODEL_PATH.exists():
        train_model()
    return joblib.load(MODEL_PATH)


model = load_model()


def predict_tumor(image_path: str):
    features = extract_features(image_path)
    prediction = model.predict([features])[0]
    probabilities = model.predict_proba([features])[0]
    confidence_score = float(np.max(probabilities))
    predicted_label = CLASS_LABELS[int(prediction)]

    if predicted_label == 'notumor':
        return 'No Tumor', confidence_score
    return f'Tumor: {predicted_label}', confidence_score


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename:
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)
            result, confidence = predict_tumor(file_location)
            return render_template(
                'index.html',
                result=result,
                confidence=f'{confidence * 100:.2f}%',
                file_path=f'/uploads/{file.filename}',
            )

    return render_template('index.html', result=None)


@app.route('/uploads/<filename>')
def get_uploaded_file(filename: str):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/health')
def health():
    return {'status': 'ok'}


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
