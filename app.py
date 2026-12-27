import cv2
from detection import AccidentDetectionModel
import numpy as np
import os
import logging
from werkzeug.utils import secure_filename
from flask import Flask, render_template, Response, request, redirect, url_for, make_response

# Live SMS is explicitly opt-in. The bundled video is a demonstration.
logger = logging.getLogger(__name__)

def send_demo_alert(probability):
    if os.environ.get("TWILIO_SMS_ENABLED", "").strip().lower() != "true":
        return False

    config = {name: os.environ.get(name, "").strip() for name in (
        "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER", "TWILIO_TO_NUMBER"
    )}
    if not all(config.values()):
        logger.warning("SMS alert skipped: incomplete Twilio configuration.")
        return False

    try:
        from twilio.rest import Client
        client = Client(config["TWILIO_ACCOUNT_SID"], config["TWILIO_AUTH_TOKEN"])
        client.messages.create(
            body=f"Accident detection DEMO: model score {probability:.2f}%.",
            from_=config["TWILIO_FROM_NUMBER"],
            to=config["TWILIO_TO_NUMBER"],
        )
        return True
    except Exception:
        # Do not expose credential or phone number details in application logs.
        logger.warning("SMS alert could not be sent.")
        return False


# Initialize accident detection model and font
model = AccidentDetectionModel("model.json", 'model_weights.h5')
font = cv2.FONT_HERSHEY_SIMPLEX

# Initialize Flask app
app = Flask(__name__)

# Define video capture function
def video_stream():
    video = cv2.VideoCapture('demo2.mp4')
    alert_attempted = False
    try:
        while True:
            ret, frame = video.read()
            if not ret:
                break
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            roi = cv2.resize(gray_frame, (250, 250))

            pred, prob = model.predict_accident(roi[np.newaxis, :, :])
            if pred == "Accident":
                prob = round(prob[0][0]*100, 2)
                if prob > 97 and not alert_attempted:
                    # At most one attempt per playback, even if several frames qualify.
                    alert_attempted = True
                    send_demo_alert(prob)

                cv2.rectangle(frame, (0, 0), (280, 40), (0, 0, 0), -1)
                cv2.putText(frame, pred+" "+str(prob), (20, 30), font, 1, (255, 255, 0), 2)
            else:
                cv2.rectangle(frame, (0, 0), (280, 40), (0, 0, 0), -1)
                cv2.putText(frame, "No Accident", (20, 30), font, 1, (255, 255, 0), 2)

            ret, jpeg = cv2.imencode('.jpg', frame)
            frame = jpeg.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        video.release()


# Define home route
@app.route('/')
def index():
    return render_template('index.html')

# Define route for real-time detection page
@app.route('/real_time_detection')
def real_time_detection():
    return Response(video_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# Define video feed route
@app.route('/video_detection')
def video_feed():
    return redirect(url_for('real_time_detection'))

# Define image upload route
@app.route('/image_upload', methods=['GET', 'POST'])
def image_upload():
    if request.method == 'POST':
        file = request.files['image']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(gray_img, (250, 250))

        pred, prob = model.predict_accident(roi[np.newaxis, :, :])
        if pred == "Accident":
            prob = round(prob[0][0]*100, 2)
            result_text = pred + " " + str(prob) + "%"
            result_color = (0, 0, 255)  # red
        else:
            result_text = "No Accident"
            result_color = (0, 255, 0)  # green

        # Draw result on image
        cv2.putText(img, result_text, (20, 30), font, 1, result_color, 2)

        # Save image with detection result
        cv2.imwrite("static/results.jpg", img)

        # Render HTML template with detection result image
        return render_template('results.html', result_image='results.jpg')

    # Render HTML template with image upload form
    return render_template('image_upload.html')


if __name__ == '__main__':
    app.run(debug=False)
