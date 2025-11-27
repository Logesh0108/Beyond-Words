from flask import Flask, render_template, request, jsonify, Response
from PIL import Image
import numpy as np
import base64
import io
import speech_recognition as sr
import cv2
import mediapipe as mp
import pickle
import os

app = Flask(__name__)

model_dict = pickle.load(open('model.p', 'rb'))
model = model_dict['model']

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y',} # Replace with your labels

accumulated_text = ""
# Define the image size
image_x, image_y = 100, 150

# Define the directory containing the alphabet images
alpha_dest = "alphabet/"

# Function to generate the GIF animation from text
# Define the function to generate the GIF animation from text
def generate_gif_from_text(inputtxt):
    inputtxt = inputtxt.lower()
    frames = []

    for char in inputtxt:
        if char == ' ':
            try:
                with Image.open(alpha_dest + 'space.gif') as img:
                    img = img.convert('RGB')
                    img = img.resize((image_x, image_y))
                    image_array = np.array(img)
                    frames.append(image_array)
            except Exception as e:
                print("Error loading space GIF image:", alpha_dest + 'space.gif')
                print("Error:", e)
        elif char.isalpha():
            try:
                with Image.open(alpha_dest + char + '_small.gif') as img:
                    img = img.convert('RGB')
                    img = img.resize((image_x, image_y))
                    image_array = np.array(img)
                    frames.append(image_array)
            except Exception as e:
                print("Error loading alphabet image:", alpha_dest + char + '_small.gif')
                print("Error:", e)
        elif char.isdigit():
            try:
                with Image.open(alpha_dest + char + '_small.gif') as img:
                    img = img.convert('RGB')
                    img = img.resize((image_x, image_y))
                    image_array = np.array(img)
                    frames.append(image_array)
            except Exception as e:
                print("Error loading digit image:", alpha_dest + char + '_small.gif')
                print("Error:", e)
        else:
            print("Unsupported character:", char)

    return frames

# Define the function to generate the GIF animation from voice recording
def generate_gif_from_voice():
    # Initialize the recognizer
    recognizer = sr.Recognizer()

    # Initialize the microphone
    microphone = sr.Microphone()

    with microphone as source:
        print("Please speak your input:")
        # Adjust for ambient noise
        recognizer.adjust_for_ambient_noise(source)
        # Capture the user's speech
        audio_data = recognizer.listen(source)

    try:
        # Convert audio to text using Google Speech Recognition
        text_input = recognizer.recognize_google(audio_data)
        print("You said:", text_input)
        # Generate GIF frames from text input
        gif_frames = generate_gif_from_text(text_input)
        return gif_frames
    except sr.UnknownValueError:
        print("Google Speech Recognition could not understand audio")
        return []
    except sr.RequestError as e:
        print("Could not request results from Google Speech Recognition service; {0}".format(e))
        return []

def generate_frames():
    global accumulated_text
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        else:
            # Process the frame and predict the gesture
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            extracted_text = ""
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    # Extract landmark coordinates
                    data_aux = []
                    x_ = []
                    y_ = []
                    for landmark in hand_landmarks.landmark:
                        x_.append(landmark.x)
                        y_.append(landmark.y)
                    for landmark in hand_landmarks.landmark:
                        data_aux.append(landmark.x - min(x_))
                        data_aux.append(landmark.y - min(y_))
                    # Make prediction
                    if model:
                        prediction = model.predict([np.asarray(data_aux)])
                        predicted_character = labels_dict[int(prediction[0])]
                        # Annotate the frame with the predicted character
                        x1, y1 = int(min(x_) * frame.shape[1]), int(min(y_) * frame.shape[0])
                        x2, y2 = int(max(x_) * frame.shape[1]), int(max(y_) * frame.shape[0])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                        cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
                        # Accumulate the extracted character
                        if len(accumulated_text) == 0 or accumulated_text[-1] != predicted_character:
                            accumulated_text += predicted_character

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/vdto_s')
def vdto_s():
    return render_template('vdto_s.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_text', methods=['GET', 'POST'])
def video_text():
    global accumulated_text
    if request.method == 'POST':
        # Reset the accumulated text when the clear request is made
        accumulated_text = ""
        return jsonify({"status": "cleared"})
    return jsonify({"text": accumulated_text})

@app.route('/vto_s', methods=['GET', 'POST'])
def vto_s():
    if request.method == 'POST':
        if 'text-input' in request.form:  # Text input
            inputtxt = request.form['text-input']
            gif_frames = generate_gif_from_text(inputtxt)  # Generate GIF frames from text input
        elif 'voice-input' in request.files:  # Voice input
            gif_frames = generate_gif_from_voice()  # Generate GIF frames from voice recording
        else:
            return render_template('vto_s.html', error_message="Invalid input")

        # Convert the frames to base64-encoded strings
        encoded_frames = []
        for frame in gif_frames:
            with io.BytesIO() as buffer:
                img = Image.fromarray(frame)
                img.save(buffer, format='GIF')
                encoded_image = base64.b64encode(buffer.getvalue())
                encoded_frames.append(encoded_image.decode('utf-8'))

        return render_template('vto_s.html', gif_frames=encoded_frames)
    else:
        return render_template('vto_s.html')

if __name__ == '__main__':
    app.run(debug=True)
