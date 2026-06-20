import cv2
import numpy as np
import mediapipe as mp
import math

# Initialize video capture and MediaPipe components
cap = cv2.VideoCapture("resources/3552819943-preview.mp4")
mpHolistic = mp.solutions.holistic
mpDraw = mp.solutions.drawing_utils
points = []

def mediaPipeDetection(image, model):
    imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model.process(imageRGB)
    return image, results

def drawing(image, results):
    # Draw pose landmarks
    if results.pose_landmarks:
        mpDraw.draw_landmarks(image, results.pose_landmarks, mpHolistic.POSE_CONNECTIONS)

def getKeyPoints(image, results):
    poseLandmarks = []
    if results.pose_landmarks:
        for poseid, poseLm in enumerate(results.pose_landmarks.landmark):
            h, w, _ = image.shape
            posex, posey, posez = int(poseLm.x * w), int(poseLm.y * h), int(poseLm.z)
            poseLandmarks.append([poseid, posex, posey])
    return poseLandmarks

def save_video_from_frames(frames, output_path, fps=30):
    if len(frames) == 0:
        print("No frames to save.")
        return

    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for MP4
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in frames:
        out.write(frame)

    out.release()
    print(f"Video saved to {output_path}")

def getGradient(pt1, pt2):
    # Calculate the gradient, handling division by zero
    try:
        return (pt2[1] - pt1[1]) / (pt2[0] - pt1[0])
    except ZeroDivisionError:
        return float('inf')  # Return infinity if the gradient is undefined

def getAngle(img, points):
    if len(points) < 3:  # Ensure we have at least 3 points to calculate the angle
        return

    pt1, pt2, pt3 = points[-3:]  # Get the last three points

    # Create vectors from points
    vector1 = np.array([pt1[0] - pt2[0], pt1[1] - pt2[1]])
    vector2 = np.array([pt3[0] - pt2[0], pt3[1] - pt2[1]])

    # Calculate the dot product and magnitudes of the vectors
    dot_product = np.dot(vector1, vector2)
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:  # Avoid division by zero
        return

    # Calculate the angle in radians and then convert to degrees
    angle_radians = np.arccos(dot_product / (magnitude1 * magnitude2))
    angle_degree = round(math.degrees(angle_radians))

    # Display the angle on the image
    cv2.rectangle(img, (pt2[0], pt2[1]), (pt2[0] - 210, pt2[1] - 25), (0, 255, 0), -1)
    cv2.putText(img, 'o', (pt2[0] - 20, pt2[1] - 15), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
    cv2.putText(img, f'Angle : {angle_degree}', (pt2[0] - 200, pt2[1]), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)


# Main loop for pose detection and angle calculation
frames = []
with mpHolistic.Holistic(min_tracking_confidence=0.6, min_detection_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image, results = mediaPipeDetection(frame, holistic)
        poseLandmarks = getKeyPoints(image, results)

        if len(poseLandmarks) > 16:  # Check for minimum number of landmarks
            points = [poseLandmarks[12][-2:], poseLandmarks[14][-2:], poseLandmarks[16][-2:]]
            drawing(image, results)
            getAngle(image, points)

        cv2.imshow("image", image)
        frames.append(image)  # Append processed frame

        if cv2.waitKey(20) & 0xff == ord('p'):
            break

cap.release()
save_video_from_frames(frames, "AngleVideo.mp4")  # Save video with .mp4 extension
cv2.destroyAllWindows()
