from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import sqlite3
import datetime
import os
import base64
from google import genai
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense

app = Flask(__name__)

MODEL_PATH = 'model/brain_tumor_weights.weights.h5'
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(150,150,1)))
model.add(MaxPool2D(2,2))
model.add(Flatten())
model.add(Dense(100, activation='relu'))
model.add(Dense(50, activation='relu'))
model.add(Dense(4, activation='softmax'))
model.load_weights(MODEL_PATH)
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

DB_PATH = 'database/predictions.db'

GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT,
            confidence REAL,
            report TEXT,
            timestamp TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()


def get_last_conv_layer_name(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in model")


def build_grad_model(model, last_conv_layer_name):
    img_input = tf.keras.Input(shape=model.input_shape[1:])
    x = img_input
    conv_output = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            conv_output = x
    return tf.keras.models.Model(inputs=img_input, outputs=[conv_output, x])


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = build_grad_model(model, last_conv_layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        class_channel = predictions[:, class_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), int(class_idx.numpy()), predictions.numpy()[0]


def generate_gradcam_image(img_resized, heatmap):
    heatmap_resized = cv2.resize(heatmap, (150, 150))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
    superimposed = cv2.addWeighted(img_rgb, 0.6, heatmap_colored, 0.4, 0)

    _, buffer = cv2.imencode('.png', superimposed)
    return base64.b64encode(buffer).decode('utf-8')


def generate_medical_report(predicted_class, confidence, all_probs):
    if client is None:
        return "LLM report unavailable: GEMINI_API_KEY not set."

    prompt = (
        "You are assisting a radiologist by drafting a preliminary AI-generated summary "
        "for a brain MRI scan. This is NOT a diagnosis, only a decision-support note.\n\n"
        "Model prediction: " + predicted_class + "\n"
        "Confidence: " + str(confidence) + "%\n"
        "Full probability breakdown: " + str(all_probs) + "\n\n"
        "Write a short, clear, plain-language report (4-6 sentences) that:\n"
        "1. States the predicted finding and confidence level\n"
        "2. Briefly explains what this class means in simple terms\n"
        "3. Notes this is an AI-assisted preliminary result requiring radiologist confirmation\n"
        "4. Avoids alarming language, stays factual and measured\n"
    )

    try:
        response = client.models.generate_content(
            model="gemini-flash-lite-latest",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return "Report generation failed: " + str(e)


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    img_resized = cv2.resize(img, (150, 150))
    img_array = img_resized.reshape(1, 150, 150, 1) / 255.0

    last_conv_layer_name = get_last_conv_layer_name(model)
    heatmap, class_idx, predictions = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

    predicted_class = class_names[class_idx]
    confidence = round(float(predictions[class_idx]) * 100, 2)
    all_probs = {class_names[i]: round(float(p) * 100, 2) for i, p in enumerate(predictions)}

    gradcam_b64 = generate_gradcam_image(img_resized, heatmap)
    report_text = generate_medical_report(predicted_class, confidence, all_probs)

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        'INSERT INTO predictions (filename, prediction, confidence, report, timestamp) VALUES (?, ?, ?, ?, ?)',
        (file.filename, predicted_class, confidence, report_text, str(datetime.datetime.now()))
    )
    conn.commit()
    conn.close()

    return jsonify({
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_probabilities': all_probs,
        'gradcam_image_base64': gradcam_b64,
        'report': report_text
    })


@app.route('/history', methods=['GET'])
def history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, filename, prediction, confidence, report, timestamp FROM predictions ORDER BY id DESC')
    rows = c.fetchall()
    conn.close()

    results = []
    for row in rows:
        results.append({
            'id': row[0],
            'filename': row[1],
            'prediction': row[2],
            'confidence': row[3],
            'report': row[4],
            'timestamp': row[5]
        })

    return jsonify(results)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True, port=5000)