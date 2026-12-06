
import cv2 as cv
import numpy as np

from cvzone.FaceDetectionModule import FaceDetector
from cvzone.FaceMeshModule import FaceMeshDetector

# نقاط مربوط به چشم
LEFT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

# ساخت تشخیص‌دهنده چهره و نقاط صورت
detector = FaceDetector()
meshdetector = FaceMeshDetector(maxFaces=1)

# اتصال مستقیم به وب‌کم
cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Webcam started. Press 'q' to quit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Error: Cannot read webcam frame.")
        break

    # آینه‌ای کردن تصویر
    frame = cv.flip(frame, 1)
    original_frame = frame.copy()

    # تشخیص چهره و نقاط صورت
    frame, bbox = detector.findFaces(frame, draw=True)
    frame, faces = meshdetector.findFaceMesh(frame, draw=True)

    gaze_direction = "Not detected"

    if bbox and faces:

        # استخراج نقاط چشم
        eye_points = np.array([
            [faces[0][p][0], faces[0][p][1]]
            for p in LEFT_EYE
        ])

        # تعیین محدوده چشم
        ex, ey, ew, eh = cv.boundingRect(eye_points)

        eye_roi = original_frame[ey:ey+eh, ex:ex+ew]

        if eye_roi.size > 0:

            # تبدیل تصویر چشم به خاکستری
            eye_roi_gr = cv.cvtColor(
                eye_roi, cv.COLOR_BGR2GRAY
            )

            # آستانه‌گذاری معکوس
            _, iris = cv.threshold(
                eye_roi_gr, 40, 255, cv.THRESH_BINARY_INV
            )

            # پیدا کردن کانتورها
            contours, _ = cv.findContours(
                iris, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE
            )

            contours = sorted(
                contours,
                key=lambda x: cv.contourArea(x),
                reverse=True
            )

            if contours:

                # پیدا کردن مرکز بزرگ‌ترین کانتور
                ix, iy, iw, ih = cv.boundingRect(contours[0])

                ix_cntr = ix + int(iw / 2)
                iy_cntr = iy + int(ih / 2)

                pupil_x = ix_cntr + ex
                pupil_y = iy_cntr + ey

                # نمایش نقطه تشخیص داده‌شده
                cv.circle(
                    frame,
                    (pupil_x, pupil_y),
                    5,
                    (0, 0, 255),
                    -1
                )

                # تخمین جهت نگاه
                eye_center = int(ew / 2)
                margin = int(ew * 0.10)

                if ix_cntr < eye_center - margin:
                    gaze_direction = "Left"

                elif ix_cntr > eye_center + margin:
                    gaze_direction = "Right"

                else:
                    gaze_direction = "Center"

    # نمایش جهت نگاه
    cv.putText(
        frame,
        "Gaze: " + gaze_direction,
        (30, 50),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # نمایش تصویر وب‌کم
    cv.imshow("Webcam Eye Tracking", frame)

    # خروج با فشردن کلید q
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# آزاد کردن دوربین و بستن پنجره‌ها
cap.release()
cv.destroyAllWindows()

print("Webcam tracking stopped.")
