
# Accident Detection System Using Flask

This project is a Flask-based application designed to detect road accidents using CCTV footage. It leverages machine learning models trained on a Kaggle dataset.

---

## Steps to Set Up the Project

### 1. Clone the Repository
To get started, clone the repository to your local machine using the following command:
```bash
git clone https://github.com/keshavsoni01/Accident-detection-system-using-Flask.git
```

### 2. Navigate to the Directory
Navigate to the project directory:
```bash
cd Accident-detection-system-using-Flask
```

### 3. Install Required Libraries
Install all the dependencies Required Like:
```bash
flask , twillio api, tensorflow, opencv
```

### 4. Run the Application
Start the application by running the `app.py` file:
```bash
python app.py
```

The bundled video is a local demonstration; live SMS is **disabled by default**. No Twilio configuration is required to view the demo. The Flask development server runs with debug mode off.

### Optional SMS demo
Only enable this in a controlled local environment with a recipient you are authorized to contact. Set the following environment variables in your shell or secret manager before launching the app:

- `TWILIO_SMS_ENABLED=true` (unset or any other value keeps alerts off)
- `TWILIO_ACCOUNT_SID`
- `TWILIO_AUTH_TOKEN`
- `TWILIO_FROM_NUMBER`
- `TWILIO_TO_NUMBER`

Use newly issued credentials, never commit their values, and keep any local `.env` files out of Git. The app reads environment variables directly; it does not automatically load `.env` files. When explicitly enabled, the demo attempts at most one SMS per video playback, and the message is labeled as a demo. This is not a production emergency notification service.

---

## Dataset Information
The dataset used for this project is sourced from Kaggle:  
[Accident Detection from CCTV Footage](https://www.kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage)

---

## Model Training
To train the model, use the Jupyter Notebook file `road-accident-detection.ipynb` included in the repository. This notebook provides the steps to train the machine learning model using the Kaggle dataset.

### Pre-Trained Model
If you prefer to use a pre-trained model, you can download it from the link below:  
[Download Pre-Trained Model](https://drive.google.com/file/d/1RgK3zSAC7E0BpKxyR8TisxWWkTdYrGpf/view?usp=sharing)

---

## Notes
- Ensure you have Python installed on your system before setting up the project.
- Make sure all required libraries are installed to avoid runtime errors.

---

### Good Luck!
