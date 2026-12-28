
import cv2
import os

# Load the face detection classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load registered face images
recognizer = cv2.face.LBPHFaceRecognizer_create()

known_faces = "known_faces"
faces = []
labels = []
names = {}

label_id = 0

for person in os.listdir(known_faces):
    person_path = os.path.join(known_faces, person)

    if not os.path.isdir(person_path):
        continue

    names[label_id] = person

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        detected = face_cascade.detectMultiScale(image, 1.3, 5)

        if len(detected) > 0:
            x, y, w, h = detected[0]
            faces.append(image[y:y+h, x:x+w])
            labels.append(label_id)

    label_id += 1

if not faces:
    print("No registered faces found. Register a face first.")
    exit()

# Train the face recognition model
recognizer.train(faces, __import__("numpy").array(labels))

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found.")
    exit()

print("Face Recognition Started. Press ESC to exit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        face = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face)

        if confidence < 70 and label in names:
            name = names[label]
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame, name, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

    cv2.imshow("Face Detection and Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()
