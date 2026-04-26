import tensorflow as tf
import numpy as np
import json
import mysql.connector
from tensorflow.keras.preprocessing import image

# PATHS
MODEL_PATH = "model/food_model.h5"
LABEL_PATH = "model/class_labels.json"
IMAGE_PATH = "test.jpg"

# LOAD MODEL
model = tf.keras.models.load_model(MODEL_PATH)

# LOAD LABELS
with open(LABEL_PATH, "r") as f:
    class_indices = json.load(f)

labels = {v: k for k, v in class_indices.items()}

# LOAD IMAGE
img = image.load_img(IMAGE_PATH, target_size=(224,224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# PREDICT FOOD
pred = model.predict(img_array)
food_name = labels[np.argmax(pred)]

print("\n🍽️ Predicted Food:", food_name)

# -------------------- MySQL CONNECTION --------------------

db = mysql.connector.connect(
    host="localhost",
    user="root",          # change if needed
    password="2502",  # your MySQL password
    database="food_nutrition"
)

cursor = db.cursor(dictionary=True)

query = """
SELECT 
    calories_per_100g, 
    protein_per_100g, 
    fat_per_100g, 
    carbs_per_100g 
FROM nutrition 
WHERE food_name = %s
"""

cursor.execute(query, (food_name,))
result = cursor.fetchone()

kg_factor = 10   # 1000g / 100g
if result:
    print("\n📦 Nutrition for 1 KG:")
    print("🔥 Calories:", result['calories_per_100g'] * kg_factor, "kcal")
    print("💪 Protein:", result['protein_per_100g'] * kg_factor, "g")
    print("🧈 Fat:", result['fat_per_100g'] * kg_factor, "g")
    print("🥖 Carbs:", result['carbs_per_100g'] * kg_factor, "g")


else:
    print("❌ Nutrition data not found for", food_name)

cursor.close()
db.close()
