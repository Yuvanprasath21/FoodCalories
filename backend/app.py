from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import numpy as np
import tensorflow as tf
import json
import mysql.connector
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model/food_model.h5"
LABEL_PATH = "model/class_labels.json"
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load labels
with open(LABEL_PATH, "r") as f:
    class_indices = json.load(f)

labels = {v: k for k, v in class_indices.items()}

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Image not received'}), 400

    file = request.files['image']
    img_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(img_path)

    # Preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict food
    pred = model.predict(img_array)
    food_name = labels[np.argmax(pred)]

    # MySQL connection
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="2502",
        database="food_nutrition"
    )

    cursor = db.cursor(dictionary=True)

    query = """
    SELECT calories_per_100g, protein_per_100g, fat_per_100g, carbs_per_100g
    FROM nutrition
    WHERE food_name = %s
    """

    cursor.execute(query, (food_name,))
    result = cursor.fetchone()

    cursor.close()
    db.close()

    if not result:
        return jsonify({'food': food_name})

    kg = 10  # 1kg = 10 × 100g

    return jsonify({
        'food': food_name,
        'calories': result['calories_per_100g'] * kg,
        'protein': result['protein_per_100g'] * kg,
        'fat': result['fat_per_100g'] * kg,
        'carbs': result['carbs_per_100g'] * kg
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
