from flask import Flask, request, render_template, send_from_directory
import numpy as np
import tensorflow as tf
import os
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

model = tf.keras.models.load_model("model/skin_lesion_final.keras")

classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

info_map = {
    "nv": {
        "name": "Common Mole (Melanocytic Nevus)",
        "risk": "🟢 Low Risk",
        "desc": "Benign skin growth formed by pigment cells.",
        "medical": "This is a common melanocytic nevus. It is non-cancerous and usually harmless. No treatment is required unless there are changes in shape, color, or size.",
        "advice": "Monitor periodically. Consult a dermatologist if any changes occur."
    },

    "mel": {
        "name": "Melanoma (Skin Cancer)",
        "risk": "🔴 High Risk",
        "desc": "Aggressive skin cancer requiring urgent attention.",
        "medical": "This pattern is highly suspicious for melanoma, a malignant tumor of melanocytes. Early detection is critical to prevent metastasis.",
        "advice": "URGENT: Consult a dermatologist immediately for biopsy and evaluation."
    },

    "bcc": {
        "name": "Basal Cell Carcinoma",
        "risk": "🔴 High Risk",
        "desc": "Slow-growing skin cancer caused by sun exposure.",
        "medical": "Basal cell carcinoma is a locally invasive skin cancer. It rarely spreads but can cause tissue damage if untreated.",
        "advice": "Seek dermatological evaluation for removal or treatment."
    },

    "akiec": {
        "name": "Actinic Keratosis",
        "risk": "🟡 Moderate Risk",
        "desc": "Pre-cancerous lesion due to sun damage.",
        "medical": "Actinic keratosis is a precancerous lesion caused by UV exposure. It may progress to squamous cell carcinoma if untreated.",
        "advice": "Regular monitoring and possible cryotherapy or topical treatment recommended."
    },

    "bkl": {
        "name": "Benign Keratosis",
        "risk": "🟢 Low–Moderate Risk",
        "desc": "Non-cancerous age-related skin growth.",
        "medical": "Seborrheic or benign keratosis is a harmless epidermal growth commonly seen with aging.",
        "advice": "No treatment needed unless irritated or for cosmetic reasons."
    },

    "df": {
        "name": "Dermatofibroma",
        "risk": "🟢 Low Risk",
        "desc": "Benign fibrous skin nodule.",
        "medical": "Dermatofibroma is a benign fibrous lesion of the skin, often following minor trauma or insect bites.",
        "advice": "No treatment required unless symptomatic."
    },

    "vasc": {
        "name": "Vascular Lesion",
        "risk": "🟢 Low Risk",
        "desc": "Blood vessel skin abnormality.",
        "medical": "Vascular lesions are benign proliferations of blood vessels in the skin, appearing red or purple.",
        "advice": "Generally harmless. Cosmetic treatment optional."
    }
}

def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(240, 240))
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    path = os.path.join("uploads", file.filename)
    file.save(path)

    img = prepare_image(path)
    prediction = model.predict(img)[0]

    top_indices = prediction.argsort()[-3:][::-1]

    results = []
    for i in top_indices:
        results.append({
            "class": classes[i],
            "confidence": float(prediction[i]) * 100
        })

    top_class = results[0]["class"]
    top_conf = results[0]["confidence"]

    info = info_map.get(top_class, {
    "name": "Unknown",
    "risk": "⚪ Unknown",
    "desc": "No description available",
    "medical": "No medical interpretation available.",
    "advice": "Consult a specialist for proper diagnosis."
})

    return render_template(
    "index.html",
    name=info["name"],
    risk=info["risk"],
    description=info["desc"],
    medical=info["medical"],
    advice=info["advice"],
    confidence=round(top_conf, 2),
    top3=results,
    image=file.filename
)

if __name__ == "__main__":
    app.run(debug=True)