import cv2
import mediapipe as mp
import numpy as np

# Inicializar mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Cargar imágenes de gestos
def load_gesture_images():
    images = {}
    gesture_names = ["Like", "Dislike", "Paz", "Saludo", "Pregunta"]
    
    for name in gesture_names:
        try:
            img = cv2.imread(f"imagenes/{name}.png")
            if img is not None:
                img = cv2.resize(img, (150, 150))
                images[name] = img
            else:
                # Crear imagen placeholder si no se encuentra el archivo
                placeholder = np.ones((150, 150, 3), dtype=np.uint8) * 128
                cv2.putText(placeholder, name, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                images[name] = placeholder
        except:
            # Crear imagen placeholder en caso de error
            placeholder = np.ones((150, 150, 3), dtype=np.uint8) * 128
            cv2.putText(placeholder, name, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            images[name] = placeholder
    
    return images

# Funciones auxiliares para detección de gestos
def finger_up(hand_landmarks, tip, dip):
    return hand_landmarks.landmark[tip].y < hand_landmarks.landmark[dip].y

def get_gesture(hand_landmarks):
    thumb_up = hand_landmarks.landmark[4].y < hand_landmarks.landmark[3].y
    thumb_down = hand_landmarks.landmark[4].y > hand_landmarks.landmark[3].y
    index_up = finger_up(hand_landmarks, 8, 6)
    middle_up = finger_up(hand_landmarks, 12, 10)
    ring_up = finger_up(hand_landmarks, 16, 14)
    pinky_up = finger_up(hand_landmarks, 20, 18)

    # Like
    if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
        return "Like"
    # Dislike
    elif thumb_down and not index_up and not middle_up and not ring_up and not pinky_up:
        return "Dislike"
    # Paz
    elif index_up and middle_up and not ring_up and not pinky_up and not thumb_up:
        return "Paz"
    # Saludo (casi todos los dedos arriba)
    elif index_up and middle_up and ring_up and pinky_up:
        return "Saludo"
    # Pregunta (solo índice)
    elif index_up and not middle_up and not ring_up and not pinky_up and not thumb_up:
        return "Pregunta"
    else:
        return None

def draw_interface(frame, current_gesture, gesture_images):
    height, width = frame.shape[:2]
    
    # Panel lateral transparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (200, height), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Mostrar imagen del gesto actual
    if current_gesture and current_gesture in gesture_images:
        gesture_img = gesture_images[current_gesture]
        y_offset = 50
        frame[y_offset:y_offset+150, 25:175] = gesture_img
        
        # Mostrar nombre del gesto
        cv2.putText(frame, current_gesture, (25, 230), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        # Mostrar mensaje de espera
        cv2.putText(frame, "Esperando", (25, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "gesto...", (25, 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Mostrar instrucciones
    instructions = [
        "Gestos disponibles:",
        "",
        "- Pulgar arriba: Like",
        "- Pulgar abajo: Dislike", 
        "- Indice + medio: Paz",
        "- Todos dedos: Saludo",
        "- Solo indice: Pregunta",
        "",
        "Presiona 'q' para salir"
    ]
    
    y_start = 280
    for i, instruction in enumerate(instructions):
        cv2.putText(frame, instruction, (10, y_start + i*20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    return frame

def main():
    # Cargar imágenes
    gesture_images = load_gesture_images()
    
    # Inicializar cámara
    cap = cv2.VideoCapture(1)  # Cambiado a 0 (cámara por defecto)
    
    # Configurar resolución para mejor rendimiento
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
    
    current_gesture = None
    
    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No se pudo leer de la cámara")
                break

            # Voltear horizontalmente para efecto espejo
            frame = cv2.flip(frame, 1)
            
            # Convertir a RGB para MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            # Detectar gestos
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Dibujar landmarks de la mano
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                    )
                    
                    # Obtener gesto
                    gesture = get_gesture(hand_landmarks)
                    if gesture:
                        current_gesture = gesture
            else:
                current_gesture = None

            # Dibujar interfaz
            frame = draw_interface(frame, current_gesture, gesture_images)

            # Mostrar frame
            cv2.imshow("Detector de Gestos", frame)
            
            # Salir con 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()