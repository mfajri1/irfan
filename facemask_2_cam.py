import cv2
import numpy as np
import tensorflow as tf
import serial
import time
import os
import RPi.GPIO as GPIO
 
# ================== SERIAL SETUP ==================
# RPi GPIO14 (TX) / GPIO15 (RX) = /dev/serial0
# Di Arduino gunakan Serial3 dengan baudrate yang sama
ser = serial.Serial(
    '/dev/serial0',
    9600,
    timeout=1
)
time.sleep(2)  # tunggu Arduino ready
 
# ================== MODEL SETUP ==================
interpreter = tf.lite.Interpreter(model_path="model/mask_model.tflite")
interpreter.allocate_tensors()
 
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
 
labels = ["mask", "no_mask"]
 
# ================== HAAR CASCADE SETUP ==================
CASCADE_DIR = "/home/rpi4b/testtf/lib/python3.13/site-packages/cv2/data"
 
face_cascade_frontal = cv2.CascadeClassifier(
    os.path.join(CASCADE_DIR, "haarcascade_frontalface_default.xml")
)
face_cascade_profile = cv2.CascadeClassifier(
    os.path.join(CASCADE_DIR, "haarcascade_profileface.xml")
)
 
if face_cascade_frontal.empty() or face_cascade_profile.empty():
    raise RuntimeError(
        "Gagal load cascade. Pastikan haarcascade_frontalface_default.xml "
        "dan haarcascade_profileface.xml ada di CASCADE_DIR."
    )
 
# ================== KAMERA SETUP ==================
cap1 = cv2.VideoCapture(0)  # kamera absensi
cap2 = cv2.VideoCapture(2)  # kamera kerumunan
 
for cap in (cap1, cap2):
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
 
# ================== GPIO SETUP ==================
LED_PIN = 4
BUZZER_PIN = 27
 
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED_PIN, GPIO.OUT)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.output(LED_PIN, GPIO.LOW)
GPIO.output(BUZZER_PIN, GPIO.LOW)
 
 
def beep(pin, times, on_time=0.15, off_time=0.15):
    """Bunyikan buzzer sejumlah 'times' kali."""
    for _ in range(times):
        GPIO.output(pin, GPIO.HIGH)
        time.sleep(on_time)
        GPIO.output(pin, GPIO.LOW)
        time.sleep(off_time)
 
 
def send_serial(msg):
    """Kirim satu baris pesan ke Arduino."""
    try:
        ser.write((msg + "\n").encode())
    except Exception as e:
        print("Serial error:", e)
 
 
def rotate_boxes_back(faces, angle, center):
    """Ubah koordinat kotak wajah dari frame yang dirotasi -> frame asli."""
    if angle == 0 or len(faces) == 0:
        return list(faces)
 
    M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
    results = []
    for (x, y, w, h) in faces:
        corners = np.array([
            [x, y, 1],
            [x + w, y, 1],
            [x, y + h, 1],
            [x + w, y + h, 1]
        ]).T
        transformed = M_inv.dot(corners)
        xs, ys = transformed[0], transformed[1]
        nx, ny = int(xs.min()), int(ys.min())
        nw, nh = int(xs.max() - xs.min()), int(ys.max() - ys.min())
        if nw > 0 and nh > 0:
            results.append((nx, ny, nw, nh))
    return results
 
 
def non_max_suppression(boxes, overlap_thresh=0.35):
    """Gabungkan kotak wajah yang saling tumpang tindih (deteksi ganda)."""
    if len(boxes) == 0:
        return []
 
    boxes = np.array(boxes, dtype=float)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    idxs = np.argsort(y2)
 
    pick = []
    while len(idxs) > 0:
        last = idxs[-1]
        pick.append(last)
 
        xx1 = np.maximum(x1[last], x1[idxs[:-1]])
        yy1 = np.maximum(y1[last], y1[idxs[:-1]])
        xx2 = np.minimum(x2[last], x2[idxs[:-1]])
        yy2 = np.minimum(y2[last], y2[idxs[:-1]])
 
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        overlap = (w * h) / areas[idxs[:-1]]
 
        idxs = np.delete(
            idxs,
            np.concatenate(([len(idxs) - 1], np.where(overlap > overlap_thresh)[0]))
        )
 
    return boxes[pick].astype(int)
 
 
def detect_faces_all_angles(gray, angles=(0, -25, 25)):
    """
    Deteksi wajah dari berbagai sudut: depan, menyamping kiri/kanan,
    dan miring atas/bawah (melalui rotasi frame), lalu digabung dengan NMS.
    """
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    all_faces = []
 
    flipped = cv2.flip(gray, 1)
 
    for angle in angles:
        if angle == 0:
            rot = gray
            rot_flipped = flipped
        else:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(gray, M, (w, h))
            rot_flipped = cv2.warpAffine(flipped, M, (w, h))
 
        # wajah menghadap depan
        frontal = face_cascade_frontal.detectMultiScale(
            rot, scaleFactor=1.15, minNeighbors=6, minSize=(80, 80)
        )
        all_faces.extend(rotate_boxes_back(frontal, angle, center))
 
        # wajah menyamping (cascade profile terlatih untuk sisi kiri)
        profile_left = face_cascade_profile.detectMultiScale(
            rot, scaleFactor=1.15, minNeighbors=6, minSize=(80, 80)
        )
        all_faces.extend(rotate_boxes_back(profile_left, angle, center))
 
        # wajah menyamping sisi kanan (pakai frame yang di-flip horizontal)
        profile_right = face_cascade_profile.detectMultiScale(
            rot_flipped, scaleFactor=1.15, minNeighbors=6, minSize=(80, 80)
        )
        mirrored = [(w - x - fw, y, fw, fh) for (x, y, fw, fh) in profile_right]
        all_faces.extend(rotate_boxes_back(mirrored, angle, center))
 
    return non_max_suppression(all_faces)
 
 
def classify_face(face_bgr):
    face = cv2.resize(face_bgr, (224, 224))
    face = face.astype(np.float32)
    face = np.expand_dims(face, axis=0)
 
    interpreter.set_tensor(input_details[0]['index'], face)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0]
 
    class_id = np.argmax(pred)
    label = labels[class_id]
    confidence = pred[class_id] * 100
    return label, confidence
 
 
# ================== STATE ==================
last_state_absen = None
last_send_time_absen = 0
cooldown_absen = 2  # detik
 
last_state_crowd = None
last_send_time_crowd = 0
cooldown_crowd = 3  # detik
 
# Beep 3x tanda sistem baru menyala
beep(BUZZER_PIN, 3)
 
while True:
 
    GPIO.output(LED_PIN, GPIO.HIGH)
 
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()
 
    if not ret1 or not ret2:
        print("Salah satu kamera tidak terbaca")
        break
 
    current_time = time.time()
 
    # ==================================================
    # KAMERA 1 (ABSENSI - WAJAH TERBESAR SAJA)
    # ==================================================
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
 
    faces1 = face_cascade_frontal.detectMultiScale(
        gray1, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
 
    if len(faces1) > 0:
        x, y, w, h = max(faces1, key=lambda f: f[2] * f[3])
        face = frame1[y:y + h, x:x + w]
 
        if face.size > 0:
            label, confidence = classify_face(face)
            current_state = "MASK" if label == "mask" else "NO_MASK"
            color = (0, 255, 0) if label == "mask" else (0, 0, 255)
 
            cv2.rectangle(frame1, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame1, f"{label} {confidence:.1f}%", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
 
            if (current_state != last_state_absen and
                    (current_time - last_send_time_absen) > cooldown_absen):
 
                if current_state == "MASK":
                    beep(BUZZER_PIN, 2)
                    send_serial("A:MASK")
                else:
                    beep(BUZZER_PIN, 4)
                    send_serial("A:NOMASK")
 
                print("ABSENSI:", current_state)
                last_state_absen = current_state
                last_send_time_absen = current_time
 
    else:
        # tidak ada wajah di kamera absensi -> LCD kosong
        if (last_state_absen is not None and
                (current_time - last_send_time_absen) > cooldown_absen):
            send_serial("A:EMPTY")
            last_state_absen = None
            last_send_time_absen = current_time
 
    # ==================================================
    # KAMERA 2 (KERUMUNAN - SEMUA WAJAH, SEGALA SUDUT)
    # ==================================================
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
 
    faces2 = detect_faces_all_angles(gray2)
 
    crowd_has_nomask = False
 
    for (x, y, w, h) in faces2:
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame2.shape[1] - x)
        h = min(h, frame2.shape[0] - y)
 
        if w < 60 or h < 60:
            continue
 
        face = frame2[y:y + h, x:x + w]
        if face.size == 0:
            continue
 
        label, confidence = classify_face(face)
        color = (0, 255, 0) if label == "mask" else (0, 0, 255)
 
        if label == "no_mask":
            crowd_has_nomask = True
 
        cv2.rectangle(frame2, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame2, f"{label} {confidence:.1f}%", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
 
    cv2.putText(
        frame2, f"Faces: {len(faces2)}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2
    )
 
    crowd_state = "NOMASK" if crowd_has_nomask else "CLEAR"
 
    if (crowd_state != last_state_crowd and
            (current_time - last_send_time_crowd) > cooldown_crowd):
 
        if crowd_state == "NOMASK":
            send_serial("C:NOMASK")
            print("CROWD: ada yang tanpa masker")
        else:
            send_serial("C:CLEAR")
 
        last_state_crowd = crowd_state
        last_send_time_crowd = current_time
 
    cv2.imshow("Absensi Camera", frame1)
    cv2.imshow("Crowd Camera", frame2)
 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
 
cap1.release()
cap2.release()
cv2.destroyAllWindows()
 
GPIO.output(LED_PIN, GPIO.LOW)
GPIO.output(BUZZER_PIN, GPIO.LOW)
GPIO.cleanup()
