# backend/app.py
# UPDATED with SMS notification functionality.

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os
import uuid
from collections import deque
from twilio.rest import Client 
from twilio.base.exceptions import TwilioRestException 

app = Flask(__name__)
CORS(app)

# --- Configuration ---
UPLOAD_FOLDER = 'patient_uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --- Twilio Configuration ---

TWILIO_ACCOUNT_SID = 'AC758d0052fec956958abac10c4bff1c2b'
TWILIO_AUTH_TOKEN = 'a00ecf1986dc3b0b6b594355592c7ac5'
TWILIO_PHONE_NUMBER = '+18122864001' 


if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
    twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    print("Twilio client initialized.")
else:
    twilio_client = None
    print("Twilio credentials not set. SMS sending will be simulated.")


# In-memory storage (for demonstration purposes)
# Now stores phone number as well
patient_data = {} 
# Use a deque to store the last 15 submissions for the doctor's portal
recent_submissions = deque(maxlen=15)

DIAGNOSIS_MODEL_PATH = 'heart_disease_model.pth'
VALIDATOR_MODEL_PATH = 'ecg_validator_model.pth'
NUM_DIAGNOSIS_CLASSES = 4
# *** FIX APPLIED HERE: Corrected 'infraction' to 'infarction' ***
DIAGNOSIS_CLASS_NAMES = ['myocardial_infarction', 'history_of_mi', 'abnormal_heartbeat', 'normal']
VALIDATOR_CLASS_NAMES = ['ECG', 'not_ECG'] 
DIAGNOSIS_REPORTS = {
    "myocardial_infarction": {
        "report_title": "⚠ *URGENT: Suspected Heart Attack (Myocardial Infarction)* ⚠",
        "ecg_findings": "The ECG shows patterns that may indicate a recent *heart attack* or a severe blockage. This is a critical finding.",
        "clinical_effect": "A heart attack happens when a part of the heart muscle is damaged due to lack of blood supply. Immediate medical attention is vital.",
        "recommendation": "*IMMEDIATE ACTION REQUIRED.* Go to the nearest emergency room or call for emergency medical help right away. Your doctor will need to perform immediate tests and treatment."
    },
    "history_of_mi": {
        "report_title": "Evidence of a *Past Heart Attack*",
        "ecg_findings": "The patterns suggest your heart has *previously experienced a heart attack*. This indicates old scarring of the heart muscle.",
        "clinical_effect": "Having had a heart attack in the past means you are at a higher risk for future heart problems.",
        "recommendation": "Please schedule a follow-up appointment with your cardiologist soon to review your history and medication plan. Secondary prevention is key."
    },
    "abnormal_heartbeat": {
        "report_title": "Potential *Abnormal Heart Rhythm* (Arrhythmia)",
        "ecg_findings": "An irregular or abnormal rhythm was detected, which could be anything from a minor skip to a serious issue affecting the heart's pumping.",
        "clinical_effect": "Abnormal rhythms can make the heart less efficient, potentially causing dizziness, palpitations, or other symptoms.",
        "recommendation": "Consult with your doctor. They may recommend further monitoring (like a Holter monitor) to capture the rhythm over a longer time for a definitive diagnosis."
    },
    "normal": {
        "report_title": "*Normal* Heart Rhythm Detected",
        "ecg_findings": "The heart's electrical pattern appears to be *normal* and regular.",
        "clinical_effect": "No immediate electrical abnormality was found in the heart.",
        "recommendation": "The ECG is normal. Please remember that a normal ECG does not rule out all heart problems. Continue to follow up with your doctor regarding any symptoms you may have."
    }
}

# --- Load Models ---
device = torch.device("cpu")
validator_model, diagnosis_model = None, None
try:
    validator_model = models.resnet18(weights=None)
    validator_model.fc = nn.Linear(validator_model.fc.in_features, 2)
    validator_model.load_state_dict(torch.load(VALIDATOR_MODEL_PATH, map_location=device))
    validator_model.eval()
    print("Validator model loaded.")
    diagnosis_model = models.resnet18(weights=None)
    diagnosis_model.fc = nn.Linear(diagnosis_model.fc.in_features, NUM_DIAGNOSIS_CLASSES)
    diagnosis_model.load_state_dict(torch.load(DIAGNOSIS_MODEL_PATH, map_location=device))
    diagnosis_model.eval()
    print("Diagnosis model loaded.")
except Exception as e:
    print(f"Error loading models: {e}")

# --- Image Transformation ---
def transform_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(image).unsqueeze(0)

# --- API Endpoints ---
@app.route('/upload_patient_data', methods=['POST'])
def upload_patient_data():
    if 'ecgFile' not in request.files:
        return jsonify({'error': 'No ECG image file provided'}), 400
    
    file = request.files['ecgFile']
    patient_name = request.form.get('patientName')
    city = request.form.get('city')
    phone = request.form.get('phone') # Get phone number

    if file.filename == '' or not patient_name or not phone:
        return jsonify({'error': 'Missing required form fields'}), 400
    
    # --- START OF FIX (This is the only change) ---
    # Clean the phone number: Remove all spaces and ensure it starts with +
    
    # 1. Remove all spaces (e.g., " +94 71 721 6478 " -> "+94717216478")
    cleaned_phone = "".join(phone.split()) 

    # 2. Ensure it starts with +
    if not cleaned_phone.startswith('+'):
        cleaned_phone = '+' + cleaned_phone
    # --- END OF FIX ---

    patient_id = str(uuid.uuid4().hex.upper()[:8])
    file_path = os.path.join(UPLOAD_FOLDER, f"{patient_id}.jpg")
    file.save(file_path)

    # Store the fully cleaned phone number
    patient_data[patient_id] = {'name': patient_name, 'city': city, 'phone': cleaned_phone, 'ecg_path': file_path}
    recent_submissions.appendleft({'id': patient_id, 'name': patient_name})
    
    return jsonify({'message': 'Upload successful', 'patient_id': patient_id}), 201

@app.route('/get_recent_submissions', methods=['GET'])
def get_recent_submissions():
    return jsonify(list(recent_submissions))

@app.route('/get_ecg/<patient_id>', methods=['GET'])
def get_ecg(patient_id):
    patient = patient_data.get(patient_id)
    if not patient or not os.path.exists(patient['ecg_path']):
        return jsonify({'error': 'Patient or ECG not found'}), 404
    return send_from_directory(UPLOAD_FOLDER, f"{patient_id}.jpg")

@app.route('/predict', methods=['POST'])
def predict():
    # ... (prediction logic remains exactly the same as before)
    if not validator_model or not diagnosis_model:
        return jsonify({'error': 'Models are not loaded'}), 500
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    try:
        image_bytes = file.read()
        tensor = transform_image(image_bytes)
        with torch.no_grad():
            validator_outputs = validator_model(tensor)
            _, validator_preds = torch.max(validator_outputs, 1)
            if VALIDATOR_CLASS_NAMES[validator_preds.item()] == 'not_ECG':
                return jsonify({'error': 'The uploaded image is not a valid ECG chart.'}), 400
        with torch.no_grad():
            outputs = diagnosis_model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            predicted_class_name = DIAGNOSIS_CLASS_NAMES[predicted_idx.item()]
            confidence_score = confidence.item() * 100
            report = DIAGNOSIS_REPORTS.get(predicted_class_name, {})
            return jsonify({
                'prediction': predicted_class_name.replace('_', ' ').title(),
                'confidence': f"{confidence_score:.2f}%",
                'report': report
            })
    except Exception as e:
        return jsonify({'error': 'Failed to process image'}), 500

# --- UPDATED: API Endpoint for SMS Notification ---
@app.route('/notify_patient', methods=['POST'])
def notify_patient():
    data = request.json
    patient_id = data.get('patientId')
    report = data.get('report')

    if not patient_id or not report:
        return jsonify({'error': 'Missing patient ID or report data'}), 400

    patient = patient_data.get(patient_id)
    if not patient:
        return jsonify({'error': 'Patient not found'}), 404

    phone_number = patient.get('phone') # e.g., '+94717216478'
    
    # Format the SMS message
    sms_message = (
        f"Cardio-AI Report for {patient.get('name')}:\n\n"
        f"Diagnosis: {report.get('prediction')}\n"
        f"Finding: {report.get('ecgFindings')}\n"
        f"Recommendation: {report.get('recommendation')}\n\n"
        f"- Please contact your doctor for a follow-up."
    )
    
    # --- SENDING SMS with Twilio ---
    if not twilio_client:
        # Fallback to simulation if client not initialized
        print("-----------------------------------------")
        print("Smart Medical Reporting System - SMS Notification SIMULATION")
        print(f"To: {phone_number}")
        print(f"Message: {sms_message}")
        print("-----------------------------------------")
        return jsonify({'message': f'SMS notification SIMULATED for patient {patient_id}'}), 200

    try:
        # Send the real SMS
        message = twilio_client.messages.create(
            messaging_service_sid='MG402334127c3d19b8e1e18641355739e3',
            body=sms_message,
            to=phone_number
        ) 

        print(f"SMS sent successfully! SID: {message.sid}")
        return jsonify({'message': f'SMS notification sent to patient {patient_id}'}), 200

    except TwilioRestException as e:
        # Handle errors (e.g., invalid phone number, trial account restrictions)
        print(f"Error sending Twilio SMS: {e}")
        return jsonify({'error': f'Failed to send SMS: {e.msg}'}), 500
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return jsonify({'error': 'An internal error occurred while sending SMS'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)