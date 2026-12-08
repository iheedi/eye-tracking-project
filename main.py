
import cv2 as cv
import mediapipe as mp
import numpy as np

# Eye contour landmarks
LEFT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

# Initialize MediaPipe Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5
)

# Load image
image = cv.imread("Images/look_center.jpg")

if image is None:
    print("Error: Image not found!")
    exit()

output = image.copy()
height, width = image.shape[:2]

# Convert image to RGB
rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)

with FaceLandmarker.create_from_options(options) as landmarker:

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    if result.face_landmarks:

        face = result.face_landmarks[0]

        # Get eye contour coordinates
        eye_points = np.array([
            [
                int(face[p].x * width),
                int(face[p].y * height)
            ]
            for p in LEFT_EYE
        ], dtype=np.int32)

        # Extract eye region
        ex, ey, ew, eh = cv.boundingRect(eye_points)

        eye_roi = image[ey:ey + eh, ex:ex + ew]

        # Create mask for the eye shape
        mask = np.zeros((eh, ew), dtype=np.uint8)

        local_eye_points = eye_points - np.array([ex, ey])

        cv.fillPoly(
            mask,
            [local_eye_points],
            255
        )

        # Convert eye region to grayscale
        eye_gray = cv.cvtColor(
            eye_roi,
            cv.COLOR_BGR2GRAY
        )

        # Apply Gaussian blur
        eye_blur = cv.GaussianBlur(
            eye_gray,
            (5, 5),
            0
        )

        # Ignore pixels outside the eye shape
        gray_for_threshold = eye_blur.copy()
        gray_for_threshold[mask == 0] = 255

        # Apply inverse Otsu thresholding
        _,threshold_eye = cv.threshold(
           gray_for_threshold,
           40,
           255,
           cv.THRESH_BINARY_INV
)
        threshold_eye[mask == 0] = 0

        # Close small gaps in dark regions
        kernel = np.ones((3, 3), np.uint8)

        threshold_eye = cv.morphologyEx(
            threshold_eye,
            cv.MORPH_CLOSE,
            kernel
        )

        # Find contours
        contours, _ = cv.findContours(
            threshold_eye,
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_SIMPLE
        )

        # Filter possible pupil contours
        eye_area = ew * eh
        candidates = []

        for contour in contours:

            area = cv.contourArea(contour)

            if area < eye_area * 0.01:
                continue

            if area > eye_area * 0.35:
                continue

            x, y, w, h = cv.boundingRect(contour)

            if h == 0:
                continue

            aspect_ratio = w / h

            if aspect_ratio < 0.4 or aspect_ratio > 2.5:
                continue

            center_x = x + w / 2
            center_y = y + h / 2

            if center_y < eh * 0.15 or center_y > eh * 0.85:
                continue

            candidates.append(contour)

        if candidates:

            # Select the largest suitable dark contour
            pupil_contour = max(
                candidates,
                key=cv.contourArea
            )

            # Calculate contour center using moments
            M = cv.moments(pupil_contour)

            if M["m00"] != 0:

                pupil_x = int(M["m10"] / M["m00"]) + ex
                pupil_y = int(M["m01"] / M["m00"]) + ey

                # Draw selected contour
                contour_shifted = pupil_contour + np.array(
                    [[[ex, ey]]]
                )

                cv.drawContours(
                    output,
                    [contour_shifted],
                    -1,
                    (255, 0, 255),
                    1
                )

                # Draw estimated pupil position
                cv.circle(
                    output,
                    (pupil_x, pupil_y),
                    4,
                    (0, 0, 255),
                    -1
                )

                # Compare pupil position with eye center
                eye_center = ew // 2
                pupil_position = pupil_x - ex

                margin = int(ew * 0.15)

                if pupil_position < eye_center - margin:
                    gaze_direction = "Left"

                elif pupil_position > eye_center + margin:
                    gaze_direction = "Right"

                else:
                    gaze_direction = "Center"

                print("Pupil center:", pupil_x, pupil_y)
                print("Eye center:", ex + eye_center)
                print("Gaze Direction:", gaze_direction)

                # Display gaze direction
                cv.putText(
                    output,
                    gaze_direction,
                    (ex, max(ey - 10, 25)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:
                print("Could not calculate contour center.")

        else:
            print("No suitable pupil contour found.")

        # Draw eye boundary
        cv.polylines(
            output,
            [eye_points],
            True,
            (255, 0, 0),
            1
        )

        # Display processing stages
        cv.imshow("Eye ROI", eye_roi)
        cv.imshow("Gray Eye", eye_gray)
        cv.imshow("Threshold Eye", threshold_eye)
        cv.imshow("Face and Detection", output)

    else:
        print("Face not detected!")

cv.waitKey(0)
cv.destroyAllWindows()
