
import cv2
import serial
import time
import numpy as np

# ==========================================
# 1. KONFIGURASI SISTEM
# ==========================================

SERIAL_PORT = "COM10"
BAUD_RATE = 9600

CAM_WIDTH = 640
CAM_HEIGHT = 480

NIM = "20240120065"

# ==========================================
# 2. KONEKSI SERIAL
# ==========================================

ser = serial.Serial(
    SERIAL_PORT,
    BAUD_RATE,
    timeout=1
)

time.sleep(2)

print("Serial berhasil dibuka.")

# ==========================================
# 3. LOAD HAAR CASCADE
# ==========================================

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_alt.xml"
)

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    ser.close()
    raise IOError("Gagal memuat cascade.")

# ==========================================
# 4. INISIALISASI WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

if not cap.isOpened():
    ser.close()
    raise IOError("Webcam tidak dapat dibuka.")

# ==========================================
# 5. PREPROCESSING
# ==========================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# ==========================================
# 6. VARIABEL SISTEM
# ==========================================

last_output = None
smooth_output = None

cx = 0
cy = 0

raw_angle = 0.0
target_angle = 0.0

face_detected = False

fps = 0
prev_time = time.perf_counter()

# ==========================================
# 7. KONFIGURASI DASHBOARD
# ==========================================

VIDEO_W = 640
VIDEO_H = 480

PANEL_W = 320
HEADER_H = 60

DASH_WIDTH = VIDEO_W + PANEL_W
DASH_HEIGHT = VIDEO_H + HEADER_H

# Warna BGR
BG = (25, 27, 32)
PANEL_BG = (35, 38, 45)
WHITE = (245, 245, 245)
GREEN = (50, 220, 100)
YELLOW = (0, 220, 255)
RED = (50, 50, 240)
GRAY = (160, 165, 175)
BLUE = (255, 160, 70)

# ==========================================
# 8. FUNGSI PANEL DASHBOARD
# ==========================================

def draw_text(
    image,
    text,
    position,
    color=WHITE,
    scale=0.55,
    thickness=1
):
    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_card(
    image,
    title,
    value,
    x,
    y,
    value_color=WHITE
):
    cv2.rectangle(
        image,
        (x, y),
        (x + 280, y + 70),
        PANEL_BG,
        -1
    )

    draw_text(
        image,
        title,
        (x + 14, y + 24),
        GRAY,
        0.45
    )

    draw_text(
        image,
        value,
        (x + 14, y + 53),
        value_color,
        0.75,
        2
    )


# ==========================================
# 9. PROGRAM UTAMA
# ==========================================

print("Dashboard Face Tracking dimulai.")
print("Tekan Q untuk keluar.")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Gagal membaca webcam.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Pastikan ukuran frame sesuai
        frame = cv2.resize(
            frame,
            (VIDEO_W, VIDEO_H)
        )

        # Grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # CLAHE
        gray = clahe.apply(gray)

        # ==================================
        # 10. FACE DETECTION
        # ==================================

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(60, 60)
        )

        face_detected = len(faces) > 0

        # ==================================
        # 11. GARIS TENGAH KAMERA
        # ==================================

        center_x = VIDEO_W // 2

        cv2.line(
            frame,
            (center_x, 0),
            (center_x, VIDEO_H),
            YELLOW,
            1
        )

        cv2.circle(
            frame,
            (center_x, VIDEO_H // 2),
            5,
            YELLOW,
            2
        )

        # ==================================
        # 12. PROSES WAJAH
        # ==================================

        if face_detected:

            x, y, w, h = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            cx = int(x + w / 2)
            cy = int(y + h / 2)

            # Linear Mapping 0-180 derajat
            inMin = 0
            inMax = VIDEO_W

            outMin = 0
            outMax = 180

            ratio = (
                (cx - inMin)
                / (inMax - inMin)
            )

            raw_angle = outMin + (
                ratio * (outMax - outMin)
            )

            raw_angle = max(
                0,
                min(180, raw_angle)
            )

            raw_angle = round(raw_angle, 1)

            # Smoothing
            if smooth_output is None:

                smooth_output = raw_angle

            else:

                smooth_output = (
                    0.75 * smooth_output
                    + 0.25 * raw_angle
                )

            target_angle = round(
                smooth_output,
                1
            )

            # Kirim data serial
            if (
                last_output is None
                or abs(target_angle - last_output) >= 2
            ):

                data = f"{target_angle:.1f}\r\n"

                ser.write(
                    data.encode("ascii")
                )

                last_output = target_angle

            # Bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                GREEN,
                2
            )

            # Titik pusat wajah
            cv2.circle(
                frame,
                (cx, cy),
                6,
                RED,
                -1
            )

            # Garis dari pusat wajah ke pusat frame
            cv2.line(
                frame,
                (center_x, VIDEO_H // 2),
                (cx, cy),
                GREEN,
                1
            )

            # Informasi di atas bounding box
            face_text = (
                f"X:{cx} Y:{cy} "
                f"ANGLE:{target_angle:.1f}"
            )

            text_y = max(y - 12, 20)

            draw_text(
                frame,
                face_text,
                (x, text_y),
                YELLOW,
                0.48,
                1
            )

        # ==================================
        # 13. FPS CALCULATION
        # ==================================

        current_time = time.perf_counter()

        elapsed = current_time - prev_time

        if elapsed > 0:
            fps = 1.0 / elapsed

        prev_time = current_time

        # ==================================
        # 14. MEMBUAT DASHBOARD
        # ==================================

        dashboard = np.zeros(
            (DASH_HEIGHT, DASH_WIDTH, 3),
            dtype=np.uint8
        )

        dashboard[:] = BG

        # Header
        cv2.rectangle(
            dashboard,
            (0, 0),
            (DASH_WIDTH, HEADER_H),
            PANEL_BG,
            -1
        )

        draw_text(
            dashboard,
            "REAL-TIME FACE TRACKING SYSTEM",
            (20, 38),
            GREEN,
            0.8,
            2
        )

        # Area video
        dashboard[
            HEADER_H:HEADER_H + VIDEO_H,
            0:VIDEO_W
        ] = frame

        # Panel kanan
        panel_x = VIDEO_W

        cv2.rectangle(
            dashboard,
            (panel_x, HEADER_H),
            (DASH_WIDTH, DASH_HEIGHT),
            BG,
            -1
        )

        draw_text(
            dashboard,
            "SYSTEM MONITORING",
            (panel_x + 18, HEADER_H + 30),
            WHITE,
            0.65,
            2
        )

        # Status face detection
        if face_detected:
            face_status = "FACE DETECTED"
            face_color = GREEN
        else:
            face_status = "FACE NOT DETECTED"
            face_color = RED

        draw_card(
            dashboard,
            "FACE DETECTION STATUS",
            face_status,
            panel_x + 15,
            115,
            face_color
        )

        # Koordinat wajah
        if face_detected:
            coordinate_value = f"X: {cx}   Y: {cy}"
        else:
            coordinate_value = "Waiting for face"

        draw_card(
            dashboard,
            "FACE COORDINATES",
            coordinate_value,
            panel_x + 15,
            195,
            YELLOW
        )

        # Linear mapping
        draw_card(
            dashboard,
            "LINEAR MAPPING",
            f"{raw_angle:.1f} deg",
            panel_x + 15,
            275,
            BLUE
        )

        # Servo angle
        draw_card(
            dashboard,
            "SERVO OUTPUT",
            f"{target_angle:.1f} deg",
            panel_x + 15,
            355,
            GREEN
        )

        # FPS
        draw_card(
            dashboard,
            "CAMERA FRAME RATE",
            f"{fps:.1f} FPS",
            panel_x + 15,
            435,
            YELLOW
        )

        # ==================================
        # 15. STATUS SERIAL DAN IDENTITAS
        # ==================================

        if ser.is_open:
            serial_status = "SERIAL PORT OPEN"
            serial_color = GREEN
        else:
            serial_status = "SERIAL PORT CLOSED"
            serial_color = RED

        cv2.rectangle(
            dashboard,
            (0, 550),
            (DASH_WIDTH, DASH_HEIGHT),
            PANEL_BG,
            -1
        )

        draw_text(
            dashboard,
            f"SERIAL: {serial_status}",
            (18, 580),
            serial_color,
            0.5,
            2
        )

        draw_text(
            dashboard,
            f"STUDENT ID: {NIM}",
            (680, 580),
            WHITE,
            0.5
        )

        draw_text(
            dashboard,
            "PRESS Q TO EXIT",
            (850, 580),
            GRAY,
            0.45
        )

        # ==================================
        # 16. TAMPILKAN DASHBOARD
        # ==================================

        cv2.imshow(
            "Visual Face Tracking Dashboard",
            dashboard
        )

        # Keluar dengan tombol Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    if ser.is_open:
        ser.close()

    print("Program dihentikan.")
    print("Koneksi serial ditutup.")
