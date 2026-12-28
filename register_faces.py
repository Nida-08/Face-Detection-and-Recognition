import cv2
import os

def register_face(name):
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Camera not found.")
        return

    print("Look at the camera. Press SPACE to capture your face.")
    print("Press ESC to cancel.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to capture image.")
            break

        cv2.imshow("Face Registration", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            os.makedirs("known_faces", exist_ok=True)

            file_path = os.path.join(
                "known_faces", name + ".jpg"
            )

            cv2.imwrite(file_path, frame)
            print("Face registered successfully!")
            break

        elif key == 27:
            print("Registration cancelled.")
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    person_name = input("Enter person's name: ")
    register_face(person_name)
