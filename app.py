from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model("al_real_model.h5")

# Define the class labels
class_labels = ['AI Generated', 'Real']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('result.html', prediction="No file uploaded")

    file = request.files['file']
    if file.filename == '':
        return render_template('result.html', prediction="No file selected")

    # Save uploaded image temporarily
    filepath = os.path.join('static', file.filename)
    os.makedirs('static', exist_ok=True)
    file.save(filepath)

    # Preprocess the image
    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_class = "AI Generated" if prediction[0][0] > 0.5 else "Real"

    # Return result
    return render_template('result.html', prediction=predicted_class, image_path=filepath)

if __name__ == '__main__':
    app.run(debug=True)
