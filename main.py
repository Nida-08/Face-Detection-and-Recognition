
import cv2
import face_recognition
import os

# Load the Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

known_encodings = []
known_names = []

# Load registered faces
def load_known_faces():
    folder = "known_faces"

    if not os.path.exists(folder):
        os.makedirs(folder)
        print("No registered faces found.")
        return

    for filename in os.listdir(folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(folder, filename)

            image = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0])
                print("Loaded:", filename)

# Start face detection and recognition
def start_camera():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Cannot access webcam.")
        return

    print("Face detection started. Press Q to quit.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to read camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        for (x, y, w, h) in faces:
            location = (y, x + w, y + h, x)

            encodings = face_recognition.face_encodings(
                rgb_frame,
                known_face_locations=[location]
            )

            name = "Unknown"

            if encodings and known_encodings:
                matches = face_recognition.compare_faces(
                    known_encodings,
                    encodings[0],
                    tolerance=0.5
                )

                distances = face_recognition.face_distance(
                    known_encodings,
                    encodings[0]
                )

                best_match = distances.argmin()

                if matches[best_match]:
                    name = known_names[best_match]

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(
                frame, (x, y), (x + w, y + h), color, 2
            )

            cv2.putText(
                frame,
                name,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        cv2.imshow("Face Detection and Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    load_known_faces()
    start_camera()
