import cv2
import mediapipe as mp
import time
import math


# ==========================================
# INITIALIZE MEDIAPIPE
# ==========================================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ==========================================
# OPEN WEBCAM
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Unable to open webcam.")
    face_mesh.close()
    raise SystemExit(1)


# ==========================================
# FPS VARIABLES
# ==========================================

previous_time = 0


# ==========================================
# CALCULATE DISTANCE
# ==========================================

def calculate_distance(point1, point2):
    """Calculate the Euclidean distance between two pixel coordinates."""
    return math.sqrt(
        (point2[0] - point1[0]) ** 2 +
        (point2[1] - point1[1]) ** 2
    )


# ==========================================
# MAIN PROGRAM
# ==========================================

try:
    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            print("Unable to read from webcam.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Get frame dimensions
        height, width, _ = frame.shape

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect facial landmarks
        results = face_mesh.process(rgb_frame)

        # ==================================
        # DEFAULT VALUES
        # ==================================

        expression_status = "NO FACE DETECTED"
        smile_score = 0

        status_color = (150, 150, 150)       # Grey
        indicator_color = (150, 150, 150)    # Grey

        # ==================================
        # FACE DETECTION
        # ==================================

        if results.multi_face_landmarks:

            for face_landmarks in results.multi_face_landmarks:

                landmarks = face_landmarks.landmark

                # Mouth landmarks
                left_corner = landmarks[61]
                right_corner = landmarks[291]
                upper_lip = landmarks[13]
                lower_lip = landmarks[14]

                # Convert normalized coordinates to pixels
                left_point = (
                    int(left_corner.x * width),
                    int(left_corner.y * height)
                )

                right_point = (
                    int(right_corner.x * width),
                    int(right_corner.y * height)
                )

                upper_point = (
                    int(upper_lip.x * width),
                    int(upper_lip.y * height)
                )

                lower_point = (
                    int(lower_lip.x * width),
                    int(lower_lip.y * height)
                )

                # ==================================
                # CALCULATE MOUTH MEASUREMENTS
                # ==================================

                mouth_width = calculate_distance(
                    left_point,
                    right_point
                )

                mouth_center_y = (
                    upper_point[1] + lower_point[1]
                ) / 2

                corner_center_y = (
                    left_point[1] + right_point[1]
                ) / 2

                # ==================================
                # CALCULATE CORNER LIFT
                # ==================================

                if mouth_width > 0:
                    corner_lift = (
                        mouth_center_y - corner_center_y
                    ) / mouth_width
                else:
                    corner_lift = 0

                # Rough smile score estimate
                smile_score = int(
                    max(0, min(100, corner_lift * 500))
                )

                # ==================================
                # CLASSIFY MOUTH SHAPE
                # ==================================

                if corner_lift > 0.04:

                    # SMILING - GREEN
                    expression_status = "SMILING"
                    status_color = (0, 255, 0)
                    indicator_color = (0, 255, 0)

                elif corner_lift < -0.02:

                    # POSSIBLE SAD / DOWNturned MOUTH - RED
                    expression_status = "SAD"
                    status_color = (0, 0, 255)
                    indicator_color = (0, 0, 255)

                else:

                    # SERIOUS / NEUTRAL MOUTH - YELLOW
                    expression_status = "SERIOUS"
                    status_color = (0, 255, 255)
                    indicator_color = (0, 255, 255)

                # ==================================
                # DRAW FACIAL LANDMARKS
                # ==================================

                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 255, 0),
                        thickness=1,
                        circle_radius=1
                    )
                )

                # Draw mouth corner points
                cv2.circle(
                    frame,
                    left_point,
                    5,
                    (255, 0, 0),
                    -1
                )

                cv2.circle(
                    frame,
                    right_point,
                    5,
                    (255, 0, 0),
                    -1
                )

        # ==========================================
        # DISPLAY EXPRESSION STATUS
        # ==========================================

        cv2.putText(
            frame,
            expression_status,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            status_color,
            2
        )

        # ==========================================
        # DISPLAY SMILE SCORE
        # ==========================================

        cv2.putText(
            frame,
            f"Smile Score: {smile_score}%",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ==========================================
        # LARGE EXPRESSION INDICATOR
        # ==========================================

        indicator_x = width - 100
        indicator_y = 120
        indicator_radius = 65

        # Indicator circle
        cv2.circle(
            frame,
            (indicator_x, indicator_y),
            indicator_radius,
            indicator_color,
            5
        )

        # Left eye
        cv2.circle(
            frame,
            (indicator_x - 22, indicator_y - 15),
            6,
            indicator_color,
            -1
        )

        # Right eye
        cv2.circle(
            frame,
            (indicator_x + 22, indicator_y - 15),
            6,
            indicator_color,
            -1
        )

        # Mouth
        cv2.ellipse(
            frame,
            (indicator_x, indicator_y + 5),
            (30, 25),
            0,
            20,
            160,
            indicator_color,
            4
        )

        # ==========================================
        # CALCULATE AND DISPLAY FPS
        # ==========================================

        current_time = time.time()

        fps = (
            1 / (current_time - previous_time)
            if previous_time else 0
        )

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # ==========================================
        # DISPLAY CAMERA WINDOW
        # ==========================================

        cv2.imshow("AI Facial Expression Detector", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    # Release resources even if an error occurs
    camera.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("AI Facial Expression Detector closed successfully.")
