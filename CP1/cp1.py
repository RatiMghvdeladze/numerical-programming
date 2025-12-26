import cv2

#define real-world scale (meters per pixel)
meters_per_pixel = 0.01

#function to calculate Euclidean distance
def calculate_distance(point1, point2):
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

#function to calculate speed in km/h
def calculate_speed(point1, point2, time_interval):
    dist_pixels = calculate_distance(point1, point2)
    dist_meters = dist_pixels * meters_per_pixel
    speed_mps = dist_meters / time_interval
    speed_kph = speed_mps * 3.6
    return speed_kph

#kalman filter setup
class KalmanFilter:
    def __init__(self):
        self.state = [0, 0, 0, 0]  # [x, y, vx, vy]
        self.transition_matrix = [[1, 0, 1, 0],
                                  [0, 1, 0, 1],
                                  [0, 0, 1, 0],
                                  [0, 0, 0, 1]]
        self.process_noise = 0.03

    def predict(self): #predict updates the position based on velocity
        self.state[0] += self.state[2]  #x += v_x
        self.state[1] += self.state[3]  #y += v_y
        return self.state[:2]

    def correct(self, measurement): #correct updates the position using new measurements
        self.state[0] = measurement[0] #update x position
        self.state[1] = measurement[1]  #update y position

kalman = KalmanFilter()

#load the video
cap = cv2.VideoCapture('snooker.mp4')
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30
frame_time = 1 / fps

cv2.namedWindow('Ball Detection', cv2.WINDOW_NORMAL)

#background subtractor for motion detection
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

#tracking variables
prev_centroids = {}
object_id = 0
max_distance = 50
min_contour_area = 100
max_contour_area = 3000

#define green and white color ranges
green_lower = (35, 40, 40)
green_upper = (85, 255, 255)
white_lower = (0, 0, 168)
white_upper = (172, 111, 255)

#initialize playback controls
paused = False
is_fullscreen = False

while cap.isOpened():
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        #mask to define the green table area (ROI)
        green_mask = cv2.inRange(hsv_frame, green_lower, green_upper)

        #mask for the white ball within the ROI
        white_mask = cv2.inRange(hsv_frame, white_lower, white_upper)
        table_mask = cv2.bitwise_and(white_mask, green_mask)

        #detect moving objects using background subtraction and ROI mask
        fg_mask = bg_subtractor.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        combined_mask = cv2.bitwise_and(fg_mask, table_mask)

        #process contours in the masked area
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        current_centroids = []
        object_count = 0  #initialize object counter

        for contour in contours:
            area = cv2.contourArea(contour)
            if min_contour_area < area < max_contour_area:
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    current_centroids.append((cx, cy))
                    object_count += 1  #increment counter by 1

                    #draw centroids on detected objects
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                    cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)

        #match current centroids with previous centroids
        matches = {}
        used_current_centroids = set()
        for prev_id, prev_centroid in prev_centroids.items():
            best_match = None
            best_distance = max_distance
            for i, curr_centroid in enumerate(current_centroids):
                if i not in used_current_centroids:
                    dist = calculate_distance(prev_centroid, curr_centroid)
                    if dist < best_distance:
                        best_distance = dist
                        best_match = i
            if best_match is not None:
                matches[prev_id] = current_centroids[best_match]
                used_current_centroids.add(best_match)

        #display speeds for matched centroids
        new_centroids = {}
        for prev_id, curr_centroid in matches.items():
            speed_kph = calculate_speed(prev_centroids[prev_id], curr_centroid, frame_time)
            new_centroids[prev_id] = curr_centroid

            #kalman filter update for smoother tracking
            kalman.correct(curr_centroid)
            pred_x, pred_y = kalman.predict()

            #display speed text following the object7
            text = f'{speed_kph:.2f} km/h'
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x, text_y = pred_x - text_size[0] // 2, pred_y - 15
            overlay = frame.copy()
            cv2.rectangle(overlay, (text_x - 10, text_y - 30), (text_x + text_size[0] + 10, text_y + 10), (50, 50, 50), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        #assign new IDs to unmatched current centroids
        for i, curr_centroid in enumerate(current_centroids):
            if i not in used_current_centroids:
                object_id += 1
                new_centroids[object_id] = curr_centroid

        prev_centroids = new_centroids

        #display the count of distinct moving objects
        cv2.putText(frame, f'Moving Objects: {object_count}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        #display the frame
        cv2.imshow('Ball Detection', frame)

    #add keyboard controls, including playback, pause,quit ...
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        paused = not paused
    elif key == ord('f'):
        is_fullscreen = not is_fullscreen
        cv2.setWindowProperty('Ball Detection', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)
    elif key == ord('b') and not paused:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, cap.get(cv2.CAP_PROP_POS_MSEC) - 3000))
    elif key == ord('n') and not paused:
        cap.set(cv2.CAP_PROP_POS_MSEC, cap.get(cv2.CAP_PROP_POS_MSEC) + 3000)

cap.release()
cv2.destroyAllWindows()