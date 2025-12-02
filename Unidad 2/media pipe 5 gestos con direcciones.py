import sys
import cv2
import mediapipe as mp
import numpy as np
from PyQt5 import QtWidgets, uic, QtGui, QtCore


class GestureApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi("pyqtinterfaz.ui", self)  # Asegúrate de que el .ui está en el mismo directorio

        # QLabel de la cámara
        self.label_camara = self.findChild(QtWidgets.QLabel, "label_camara")
        self.label_gesto = self.findChild(QtWidgets.QLabel, "label_gesto")
        self.label_nombre = self.findChild(QtWidgets.QLabel, "label_nombre")
        self.btn_salir = self.findChild(QtWidgets.QPushButton, "btn_salir")

        # Cargar imágenes de gestos
        self.gesture_images = self.load_gesture_images()

        # Inicializar cámara (usa 0 si solo tienes una)
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            QtWidgets.QMessageBox.critical(self, "Error", "No se pudo acceder a la cámara.")
            sys.exit(1)

        # Temporizador para actualizar frames
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # Botón para salir
        self.btn_salir.clicked.connect(self.close)

        # Inicializar MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils

        self.current_gesture = None

    def load_gesture_images(self):
        """Carga las imágenes de referencia de gestos"""
        images = {}
        gesture_names = ["Like", "Dislike", "Paz", "Saludo", "Pregunta"]
        for name in gesture_names:
            path = f"imagenes/{name}.png"
            img = cv2.imread(path)
            if img is not None:
                img = cv2.resize(img, (120, 120))
                images[name] = img
            else:
                print(f"[ADVERTENCIA] No se encontró la imagen: {path}")
        return images

    def get_gesture(self, hand_landmarks):
        """Detecta el gesto basado en la posición de los dedos"""
        def finger_up(tip, dip):
            return hand_landmarks.landmark[tip].y < hand_landmarks.landmark[dip].y

        # Coordenadas de los dedos
        thumb_up = hand_landmarks.landmark[4].y < hand_landmarks.landmark[3].y
        thumb_down = hand_landmarks.landmark[4].y > hand_landmarks.landmark[3].y
        index_up = finger_up(8, 6)
        middle_up = finger_up(12, 10)
        ring_up = finger_up(16, 14)
        pinky_up = finger_up(20, 18)

        # Reglas básicas
        if thumb_up and not (index_up or middle_up or ring_up or pinky_up):
            return "Like"
        elif thumb_down and not (index_up or middle_up or ring_up or pinky_up):
            return "Dislike"
        elif index_up and middle_up and not (ring_up or pinky_up or thumb_up):
            return "Paz"
        elif index_up and middle_up and ring_up and pinky_up:
            return "Saludo"
        elif index_up and not (middle_up or ring_up or pinky_up or thumb_up):
            return "Pregunta"
        else:
            return None

    def update_frame(self):
        """Actualiza el frame de la cámara y detecta gestos"""
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        self.current_gesture = None
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                gesture = self.get_gesture(hand_landmarks)
                if gesture:
                    self.current_gesture = gesture

        # Mostrar cámara
        height, width, channel = frame.shape
        step = channel * width
        q_img = QtGui.QImage(frame.data, width, height, step, QtGui.QImage.Format_BGR888)
        self.label_camara.setPixmap(QtGui.QPixmap.fromImage(q_img))

        # Mostrar imagen del gesto y nombre
        if self.current_gesture and self.current_gesture in self.gesture_images:
            gesto_img = cv2.cvtColor(self.gesture_images[self.current_gesture], cv2.COLOR_BGR2RGB)
            qimg_gesto = QtGui.QImage(
                gesto_img.data,
                gesto_img.shape[1],
                gesto_img.shape[0],
                gesto_img.strides[0],
                QtGui.QImage.Format_RGB888
            )
            self.label_gesto.setPixmap(QtGui.QPixmap.fromImage(qimg_gesto))
            self.label_nombre.setText(self.current_gesture)
        else:
            self.label_gesto.clear()
            self.label_nombre.setText("Esperando gesto...")

    def closeEvent(self, event):
        """Liberar recursos al cerrar"""
        if self.cap.isOpened():
            self.cap.release()
        self.timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = GestureApp()
    window.show()
    sys.exit(app.exec_())

