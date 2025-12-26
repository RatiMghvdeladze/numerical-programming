import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib
from scipy.ndimage import gaussian_filter

matplotlib.use('TkAgg')


def sobel_filters(image):
    """apply Sobel operators to detect edges in x and y directions."""
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)

    Ix = np.zeros_like(image, dtype=np.float32)
    Iy = np.zeros_like(image, dtype=np.float32)

    #pad the image
    padded = np.pad(image, ((1, 1), (1, 1)), mode='edge')

    #apply convolution
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            Ix[i, j] = np.sum(padded[i:i + 3, j:j + 3] * Kx)
            Iy[i, j] = np.sum(padded[i:i + 3, j:j + 3] * Ky)

    return Ix, Iy


def non_max_suppression(img, D):
    """apply non-maximum suppression to thin edges."""
    M, N = img.shape
    Z = np.zeros((M, N), dtype=np.float32)

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            #0 degrees
            if (0 <= D[i, j] < 22.5) or (157.5 <= D[i, j] <= 180):
                if img[i, j] >= img[i, j + 1] and img[i, j] >= img[i, j - 1]:
                    Z[i, j] = img[i, j]
            #45 degrees
            elif (22.5 <= D[i, j] < 67.5):
                if img[i, j] >= img[i + 1, j - 1] and img[i, j] >= img[i - 1, j + 1]:
                    Z[i, j] = img[i, j]
            #90 degrees
            elif (67.5 <= D[i, j] < 112.5):
                if img[i, j] >= img[i + 1, j] and img[i, j] >= img[i - 1, j]:
                    Z[i, j] = img[i, j]
            #135 degrees
            elif (112.5 <= D[i, j] < 157.5):
                if img[i, j] >= img[i - 1, j - 1] and img[i, j] >= img[i + 1, j + 1]:
                    Z[i, j] = img[i, j]

    return Z


def hysteresis(strong_edges, weak_edges):
    """Connect edges using hysteresis."""
    M, N = strong_edges.shape
    result = np.copy(strong_edges)

    dx = [-1, -1, -1, 0, 0, 1, 1, 1]
    dy = [-1, 0, 1, -1, 1, -1, 0, 1]

    #connect weak edges to strong edges
    for i in range(1, M - 1):
        for j in range(1, N - 1):
            if weak_edges[i, j]:
                #check if any neighbor is a strong edge
                for k in range(8):
                    if result[i + dx[k], j + dy[k]]:
                        result[i, j] = True
                        break

    return result


class EdgeDetection:
    def __init__(self, sigma=1.4, kernel_size=3, low_threshold=0.1, high_threshold=0.3):
        self.sigma = sigma
        self.kernel_size = kernel_size
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def double_thresholding(self, img):
        """Apply double thresholding to classify edges."""
        high_threshold = img.max() * self.high_threshold
        low_threshold = high_threshold * self.low_threshold

        strong_edges = img > high_threshold
        weak_edges = (img >= low_threshold) & (img <= high_threshold)

        return strong_edges, weak_edges

    def detect_edges(self, image):
        """Perform custom edge detection."""
        #convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        #convert to float32
        img = image.astype(np.float32) / 255.0

        #apply Gaussian smoothing
        smoothed = gaussian_filter(img, sigma=self.sigma)

        #calculate gradients
        Ix, Iy = sobel_filters(smoothed)

        #calculate gradient magnitude and direction
        magnitude = np.sqrt(Ix ** 2 + Iy ** 2)
        direction = np.arctan2(Iy, Ix) * 180 / np.pi
        direction[direction < 0] += 180

        #non-maximum suppression
        suppressed = non_max_suppression(magnitude, direction)

        #double thresholding
        strong_edges, weak_edges = self.double_thresholding(suppressed)

        #edge tracking by hysteresis
        edges = hysteresis(strong_edges, weak_edges)

        return (edges * 255).astype(np.uint8)


def runge_kutta4(state, dt, ball_motion_system):
    k1 = np.array(ball_motion_system(state, dt))
    k2 = np.array(ball_motion_system(state + k1 * dt / 2, dt))
    k3 = np.array(ball_motion_system(state + k2 * dt / 2, dt))
    k4 = np.array(ball_motion_system(state + k3 * dt, dt))

    return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def is_valid_circle_strict(edges, x, y, r):
    """Check if a circle is valid with stricter criteria."""
    mask = np.zeros_like(edges)
    cv2.circle(mask, (int(x), int(y)), int(r), 255, 2)

    #get edge points along the circle perimeter
    edge_points = np.where(cv2.bitwise_and(edges, mask) > 0)

    #require more edge points for validation
    if len(edge_points[0]) < 20:
        return False

    #check edge point distribution
    angles = np.arctan2(edge_points[0] - y, edge_points[1] - x)
    hist, _ = np.histogram(angles, bins=8)
    if np.min(hist) < 2:
        return False

    distances = np.sqrt((edge_points[0] - y) ** 2 + (edge_points[1] - x) ** 2)
    variance = np.std(distances) / np.mean(distances)
    return variance < 0.18  #stricter variance threshold


def evaluate_circle(edges, x, y, r):
    """calculate metrics for edge uniformity and circularity with enhanced criteria."""
    mask = np.zeros_like(edges)
    cv2.circle(mask, (int(x), int(y)), int(r), 255, 2)

    #sample more points around the circle
    angles = np.linspace(0, 2 * np.pi, 48)
    sample_points = np.array([
        [int(x + r * np.cos(theta)), int(y + r * np.sin(theta))]
        for theta in angles
    ])

    strengths = []
    for px, py in sample_points:
        if 0 <= px < edges.shape[1] and 0 <= py < edges.shape[0]:
            #larger sampling region
            region = edges[max(0, py - 2):min(edges.shape[0], py + 3),
                     max(0, px - 2):min(edges.shape[1], px + 3)]
            strengths.append(np.max(region))

    uniformity = np.mean(strengths) / 255
    variability = np.std(strengths) / 255
    circularity = 1 - min(variability, 0.5)

    #additional check for edge consistency
    if len(strengths) > 0:
        zero_edges = sum(1 for s in strengths if s < 50)
        if zero_edges > len(strengths) * 0.4:  # If more than 40% of edges are missing
            uniformity *= 0.5

    return uniformity, circularity


class BallShooting:
    def __init__(self):
        self.gravity = 9.81
        self.k = 0.0001  #air resistance coefficient
        self.m = 1.0  #mass
        self.detected_targets = []
        self.start_position = None
        self.frame_pause = 15
        self.edge_detector = EdgeDetection()

        #enhanced physics parameters
        self.ball_diameter = 0.1  #meters
        self.air_density = 1.225  #kg/m^3
        self.air_viscosity = 1.81e-5  #kg/(m·s)
        self.ball_area = np.pi * (self.ball_diameter / 2) ** 2

    def detect_targets(self, image):
        """detect circular objects using custom edge detection with balanced parameters."""
        #use custom edge detector with balanced parameters
        self.edge_detector.sigma = 1.4  #restored to original value
        self.edge_detector.low_threshold = 0.1  #balanced threshold
        self.edge_detector.high_threshold = 0.3
        edges = self.edge_detector.detect_edges(image)

        #improved preprocessing for better circle detection
        blurred_image = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.8)

        #balanced HoughCircles parameters
        detected_circles = cv2.HoughCircles(
            blurred_image,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=35,  #increased minimum distance
            param1=80,  #increased edge threshold
            param2=30,  #balanced circle threshold
            minRadius=10,  #minimum radius for real balls
            maxRadius=100  #maximum radius for real balls
        )

        self.detected_targets = []

        if detected_circles is not None:
            circles = np.uint16(np.around(detected_circles[0]))
            circles = circles[circles[:, 2].argsort()[::-1]]
            occupied_area = np.zeros_like(edges, dtype=np.uint8)

            for i, (x, y, r) in enumerate(circles, 1):
                #more strict circle validation
                if not is_valid_circle_strict(edges, x, y, r):
                    continue

                mask = np.zeros_like(edges, dtype=np.uint8)
                cv2.circle(mask, (x, y), r, 255, 2)

                #stricter overlap checking
                if np.sum(cv2.bitwise_and(mask, occupied_area)) > 0.3 * np.sum(mask):
                    continue

                edge_uniformity, circularity = evaluate_circle(edges, x, y, r)
                confidence = min(edge_uniformity * circularity, 1.0)

                if confidence > 0.2:  #increased confidence threshold
                    self.detected_targets.append({
                        'id': f'Target {i}',
                        'center': (int(x), int(y)),
                        'radius': int(r),
                        'confidence': confidence
                    })
                    cv2.circle(occupied_area, (x, y), r, 255, -1)

            self.remove_overlapping_targets()

        self.start_position = self.set_random_start_position(image.shape)
        self.display_detection_results(image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), edges)
        return edges

    def remove_overlapping_targets(self):
        """filter out overlapping detections with stricter criteria."""
        filtered = []
        for target in self.detected_targets:
            overlap = False
            for existing in filtered:
                distance = np.sqrt((target['center'][0] - existing['center'][0]) ** 2 +
                                   (target['center'][1] - existing['center'][1]) ** 2)
                #more strict overlap detection
                if distance < (target['radius'] + existing['radius']) * 0.6:
                    if target['confidence'] > existing['confidence'] * 1.2:
                        filtered.remove(existing)
                        overlap = False
                    else:
                        overlap = True
                    break
            if not overlap:
                filtered.append(target)
        self.detected_targets = filtered

    def set_random_start_position(self, image_shape):
        """sets a random start position within the image bounds, avoiding targets."""
        height, width = image_shape[:2]

        #define margins to keep the start position away from image edges
        margin_x = min(50, width // 10)
        margin_y = min(50, height // 10)

        #maximum attempts to find a valid position
        max_attempts = 100
        attempts = 0

        while attempts < max_attempts:
            #generate random position within margins
            x = np.random.randint(margin_x, width - margin_x)
            y = np.random.randint(margin_y, height - margin_y)

            #check if position is valid (not too close to targets)
            valid_position = True
            min_distance = 30  #minimum distance from targets

            for target in self.detected_targets:
                distance = np.sqrt(
                    (x - target['center'][0]) ** 2 +
                    (y - target['center'][1]) ** 2
                )
                if distance < target['radius'] + min_distance:
                    valid_position = False
                    break

            if valid_position:
                return (x, y)

            attempts += 1

        #fallback position if no valid position found
        return (margin_x, height - margin_y)

    def display_detection_results(self, image, gray_image, edges):
        """visualize the results of circle detection."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(gray_image, cmap='gray')
        axes[0].set_title('Grayscale Image')
        axes[0].axis('off')

        axes[1].imshow(edges, cmap='gray')
        axes[1].set_title('Edge Detection')
        axes[1].axis('off')

        result_image = cv2.cvtColor(image.copy(), cv2.COLOR_BGR2RGB)
        for target in self.detected_targets:
            cv2.circle(result_image, target['center'], target['radius'], (0, 255, 0), 2)
            cv2.circle(result_image, target['center'], 2, (255, 0, 0), -1)
            cv2.putText(result_image, f"{target['id']} ({target['confidence']:.2f})",
                        (target['center'][0] - 20, target['center'][1] - target['radius'] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        #add the launch point to the result image
        cv2.circle(result_image, self.start_position, 5, (255, 0, 0), -1)
        cv2.putText(result_image, "Launch Point", (self.start_position[0] + 10, self.start_position[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        axes[2].imshow(result_image)
        axes[2].set_title(f'Detected Targets: {len(self.detected_targets)}')
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()

    def compute_trajectory(self, target_position):
        """generate trajectory using RK4 integration."""
        # Calculate displacement
        dx = target_position[0] - self.start_position[0]
        dy = -(target_position[1] - self.start_position[1])  #negative because y increases downward
        distance = np.sqrt(dx ** 2 + dy ** 2)

        def simulate_trajectory(initial_velocity, angle):
            """simulate trajectory using RK4 integration."""
            vx0 = initial_velocity * np.cos(angle)
            vy0 = initial_velocity * np.sin(angle)

            #estimate flight time
            t_flight = (vy0 + np.sqrt(vy0 ** 2 + 2 * self.gravity * abs(dy))) / self.gravity
            t_max = max(abs(dx) / (abs(vx0) + 1e-6), t_flight * 1.2)

            #time steps for simulation
            steps = 100
            dt = t_max / steps

            #initialize arrays
            x = np.zeros(steps)
            y = np.zeros(steps)
            vx = np.zeros(steps)
            vy = np.zeros(steps)

            #set initial conditions
            state = np.array([
                self.start_position[0],  # x
                self.start_position[1],  # y
                vx0,  # vx
                -vy0  # vy (negative because y increases downward)
            ])

            #store initial state
            x[0] = state[0]
            y[0] = state[1]
            vx[0] = state[2]
            vy[0] = state[3]

            #rk4 integration
            for i in range(1, steps):
                state = runge_kutta4(state, dt, self.ball_motion_system)
                x[i] = state[0]
                y[i] = state[1]
                vx[i] = state[2]
                vy[i] = state[3]

            return np.array([x[-1], y[-1]]), (np.linspace(0, t_max, steps), x, y)

        def objective_function(params):
            """calculate error between trajectory endpoint and target."""
            final_pos, _ = simulate_trajectory(params[0], params[1])
            return np.array([
                final_pos[0] - target_position[0],
                final_pos[1] - target_position[1]
            ])

        #initial angle and velocity estimation
        direct_angle = np.arctan2(abs(dy), abs(dx))

        #adjust parameters based on distance
        if distance < 100:  #close range
            base_angle = min(direct_angle, np.pi / 6)  #max 30 degrees
            angles = [base_angle * 0.8, base_angle, base_angle * 1.2]
            v0_guess = np.sqrt(distance * self.gravity / np.sin(2 * base_angle)) * 1.1
        else:
            base_angle = min(direct_angle * 1.1, np.pi / 3)  #max 60 degrees
            angles = [base_angle * 0.85, base_angle, base_angle * 1.15]
            v0_guess = np.sqrt(2 * self.gravity * abs(dy) +
                               (distance * self.gravity) / np.sin(2 * base_angle)) * 1.2

        velocities = [v0_guess * 0.9, v0_guess, v0_guess * 1.1]

        #optimization with multiple initial conditions
        best_params = None
        best_error = float('inf')

        for angle in angles:
            for v0 in velocities:
                params = np.array([v0, angle])

                for _ in range(20):
                    error = objective_function(params)
                    error_magnitude = np.linalg.norm(error)

                    if error_magnitude < best_error:
                        best_error = error_magnitude
                        best_params = params.copy()

                    if error_magnitude < 2.0:
                        break

                    #numerical Jacobian computation
                    try:
                        eps = 1e-6
                        J = np.zeros((2, 2))
                        for i in range(2):
                            params_plus = params.copy()
                            params_plus[i] += eps
                            params_minus = params.copy()
                            params_minus[i] -= eps
                            J[:, i] = (objective_function(params_plus) -
                                       objective_function(params_minus)) / (2 * eps)

                        #adaptive damping based on error magnitude
                        damping = min(1.0, 2.0 / (1.0 + error_magnitude))
                        delta_params = -np.linalg.pinv(J) @ error
                        params += damping * delta_params

                        #parameter constraints
                        max_velocity = 200 if distance < 100 else 300
                        max_angle = np.pi / 6 if distance < 100 else np.pi / 3
                        params[0] = np.clip(params[0], 20, max_velocity)
                        params[1] = np.clip(params[1], np.pi / 18, max_angle)

                    except np.linalg.LinAlgError:
                        continue

        if best_params is not None and best_error < 30:
            _, trajectory = simulate_trajectory(best_params[0], best_params[1])
            return trajectory

        #fallback trajectory if optimization fails
        t = np.linspace(0, 1, 100)
        x = np.linspace(self.start_position[0], target_position[0], 100)
        mid_height = min(distance * 0.25, 100) if distance < 100 else min(distance * 0.35, 150)
        y = (self.start_position[1] +
             (target_position[1] - self.start_position[1]) * t -
             mid_height * np.sin(np.pi * t))

        return t, x, y

    def ball_motion_system(self, state, t):
        x, y, vx, vy = state
        v_magnitude = np.sqrt(vx ** 2 + vy ** 2)

        #reynolds number and drag calculations
        reynolds_number = (self.air_density * v_magnitude * self.ball_diameter) / self.air_viscosity
        cd = 0.47 if reynolds_number < 1e5 else 0.07
        k = 0.5 * self.air_density * cd * self.ball_area

        dx_dt = vx
        dy_dt = vy
        dvx_dt = -(k / self.m) * vx * v_magnitude if v_magnitude > 0 else 0
        dvy_dt = -self.gravity - (k / self.m) * vy * v_magnitude if v_magnitude > 0 else -self.gravity

        return [dx_dt, dy_dt, dvx_dt, dvy_dt]

    def animate_game(self, image):
        """create an animation for the ball-shooting game."""
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        #draw targets and launch point
        for target in self.detected_targets:
            circle = plt.Circle(target['center'], target['radius'], fill=False, color='red', linewidth=2)
            ax.add_artist(circle)
            ax.text(target['center'][0], target['center'][1] - target['radius'] - 10,
                    target['id'], color='red',
                    bbox=dict(facecolor='white', alpha=0.7), ha='center')

        launch_point = plt.Circle(self.start_position, 5, color='blue', fill=True)
        ax.add_artist(launch_point)
        ax.text(self.start_position[0], self.start_position[1] - 20, 'Launch Point',
                color='blue', bbox=dict(facecolor='white', alpha=0.7))

        #animation elements
        active_ball, = ax.plot([], [], 'bo', markersize=8)
        trajectory_line, = ax.plot([], [], 'b-', alpha=0.8, linewidth=2)
        past_lines = []

        #calculate trajectories
        trajectories = []
        for target in self.detected_targets:
            t, x, y = self.compute_trajectory(target['center'])
            trajectories.append({'t': t, 'x': x, 'y': y})
            line, = ax.plot([], [], ':', color='red', alpha=1)
            past_lines.append(line)

        #prepare animation frames
        frames = []
        for i, traj in enumerate(trajectories):
            for j in range(len(traj['t'])):
                frames.append({
                    'x': traj['x'][j],
                    'y': traj['y'][j],
                    'line_x': traj['x'][:j + 1],
                    'line_y': traj['y'][:j + 1],
                    'traj_idx': i
                })
            for _ in range(self.frame_pause):
                frames.append({
                    'x': traj['x'][-1],
                    'y': traj['y'][-1],
                    'line_x': traj['x'],
                    'line_y': traj['y'],
                    'traj_idx': i
                })

        def init():
            active_ball.set_data([], [])
            trajectory_line.set_data([], [])
            for line in past_lines:
                line.set_data([], [])
            return [active_ball, trajectory_line] + past_lines

        def update(frame):
            active_ball.set_data([frame['x']], [frame['y']])
            trajectory_line.set_data(frame['line_x'], frame['line_y'])

            for i, line in enumerate(past_lines):
                if i < frame['traj_idx']:
                    line.set_data(trajectories[i]['x'], trajectories[i]['y'])
                else:
                    line.set_data([], [])

            return [active_ball, trajectory_line] + past_lines

        anim = FuncAnimation(fig, update, init_func=init,
                             frames=frames, interval=20, blit=True)
        plt.axis('equal')
        plt.tight_layout()
        return anim, fig


def main():
    try:
        image = cv2.imread('test_images/img_1.png')
        if image is None:
            raise FileNotFoundError("Image file not found.")

        game = BallShooting()
        print("Detecting targets...")
        game.detect_targets(image)

        if not game.detected_targets:
            raise ValueError("No targets detected in the image.")

        print(f"{len(game.detected_targets)} targets detected.")
        print("Launching animation...")
        anim, fig = game.animate_game(image)
        plt.show()

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()