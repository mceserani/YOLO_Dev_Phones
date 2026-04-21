import cv2
import numpy as np
import os
import requests
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURAZIONE MODELLO ---
MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Download del modello in corso...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    r = requests.get(url)
    with open(MODEL_PATH, 'wb') as f:
        f.write(r.content)

# Inizializzazione pulita per evitare il TypeError precedente
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

def process_sticker(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None: return
    h, w, _ = img.shape

    # 1. Rilevamento dei punti del viso
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    detection_result = detector.detect(mp_image)

    if detection_result.face_landmarks:
        # Creiamo una maschera per il volto
        face_mask = np.zeros((h, w), dtype=np.uint8)
        
        for face_landmarks in detection_result.face_landmarks:
            # Selezioniamo solo i punti della parte SUPERIORE del viso (Zorro Mask)
            # Questi indici coprono fronte, sopracciglia e occhi, evitando la mascella/telefono
            zorro_indices = [
                10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                162, 21, 54, 103, 67, 109, 10, 151, 9, 8, 168, 6, 197, 195, 5
            ]
            
            points = []
            for idx in zorro_indices:
                pt = face_landmarks[idx]
                points.append([int(pt.x * w), int(pt.y * h)])
            
            # Creiamo un guscio convesso per una forma più naturale che segue il profilo
            hull = cv2.convexHull(np.array(points))
            cv2.fillPoly(face_mask, [hull], 255)

        # 2. SFOCATURA ESTREMA (Effetto Nebbia Totale)
        # Usiamo un kernel enorme per distruggere i tratti somatici
        blurred_img = cv2.GaussianBlur(img, (201, 201), 100)

        # Applichiamo il blur SOLO dove c'è la maschera (volto superiore)
        # Usiamo una transizione netta per non toccare il telefono
        mask_inv = cv2.bitwise_not(face_mask)
        img_background = cv2.bitwise_and(img, img, mask=mask_inv)
        img_foreground = cv2.bitwise_and(blurred_img, blurred_img, mask=face_mask)
        img = cv2.add(img_background, img_foreground)

    # 3. RIMOZIONE SFONDO (Chroma Key ottimizzato per il tuo verde)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Calibrazione specifica sul tuo telo verde
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([90, 255, 255])
    
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    # Pulizia della maschera per evitare "buchi" nello sticker
    green_mask = cv2.dilate(green_mask, np.ones((3,3), np.uint8), iterations=1)
    not_green_mask = cv2.bitwise_not(green_mask)

    # Output finale in PNG trasparente
    b, g, r = cv2.split(img)
    dst = cv2.merge([b, g, r, not_green_mask])

    cv2.imwrite(output_path, dst)
    print(f"Sticker generato: {output_path}")

# Esegui sulla tua foto
process_sticker('IMG_0225.jpg', 'sticker_definitivo.png')