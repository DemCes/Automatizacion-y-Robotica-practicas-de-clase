import os
import cv2
import time

cam = cv2.VideoCapture(1)
contFotos = 0
totalFotos = 500
tiempo_total = 500  
intervalo = tiempo_total / totalFotos  # seconds between photos

face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

folder_path = r"C:\Automatizacion y Robotica\Unidad 2\C2-AngelFotos"
os.makedirs(folder_path, exist_ok=True)

def face_detect_box(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray_image, 1.1, 5, minSize=(40, 40))
    faces_frames = []
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 4)
        aux = image.copy()
        faces_frames.append(aux[y:y+h, x:x+w])
    return faces, faces_frames

start_time = time.time()

while contFotos < totalFotos:
    result, image = cam.read()
    if result:
        faces_detected, img_faces = face_detect_box(image)
        cv2.imshow("Camara_Principal", image)

        # Save photo every 'intervalo' seconds
        current_time = time.time()
        if current_time - start_time >= intervalo:
            filename = os.path.join(folder_path, f"Angel_{contFotos}.png")
            if len(img_faces) == 0:
                cv2.imwrite(filename, image)
            else:
                imagen_cara = cv2.resize(img_faces[0], (300, 300), interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(filename, imagen_cara)
            contFotos += 1
            start_time = current_time

        # Allow user to quit early
        if cv2.waitKey(1) == ord("q"):
            break
    else:
        print("No image detected. Please! try again")
        break

cam.release()
cv2.destroyAllWindows()