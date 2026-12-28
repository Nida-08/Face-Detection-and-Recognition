
import cv2
import os

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def register_face(name):
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Camera not found.")
        return

    folder = os.path.join("known_faces", name)
    os.makedirs(folder, exist_ok=True)

    count = 0

    print("Look at the camera.")
    print("Press SPACE to capture a face.")
    print("Press ESC to finish.")

    while count < 10:
        success, frame = camera.read()

        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(
            gray, 1.3, 5
        )

        for (x, y, w, h) in detected_faces:
            cv2.rectangle(
                frame, (x, y), (x+w, y+h), (0, 255, 0), 2
            )

        cv2.putText(
            frame, f"Captured: {count}/10",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.imshow("Face Registration", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            if len(detected_faces) > 0:
                x, y, w, h = detected_faces[0]
                face = gray[y:y+h, x:x+w]
                count += 1
                cv2.imwrite(
                    os.path.join(folder, f"{count}.jpg"), face
                )
                print(f"Image {count} saved.")
            else:
                print("No face detected. Try again.")

        elif key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()
    print(f"Registration completed. Images saved: {count}")

if __name__ == "__main__":
    person_name = input("Enter person's name: ").strip()

    if person_name:
        register_face(person_name)
    else:
        print("Name cannot be empty.")
