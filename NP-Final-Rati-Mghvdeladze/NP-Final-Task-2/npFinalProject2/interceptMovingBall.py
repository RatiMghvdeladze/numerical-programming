import numpy as np
import cv2
import random
from time import sleep
import matplotlib.pyplot as plt


class BallPhysics:
    def __init__(self, mass=0.145, drag_coefficient=0.47, area=0.0042, air_density=1.225):
        self.g = 9.81  #gravity (m/s²), positive downward
        self.mass = mass
        self.drag_coefficient = drag_coefficient
        self.area = area
        self.air_density = air_density
        self.k = 0.5 * self.air_density * self.drag_coefficient * self.area

    def estimate_final_state(self, positions, time_steps):
        positions = np.array(positions)
        time_steps = np.array(time_steps)
        velocities = np.diff(positions, axis=0) / np.diff(time_steps)[:, None]
        if len(velocities) == 0:
            raise ValueError("Insufficient data to estimate velocity.")
        self.final_velocity = velocities[-1]
        self.final_position = positions[-1]

    def ball_motion_ode(self, t, state):
        x, y, vx, vy = state
        v = np.sqrt(vx ** 2 + vy ** 2)

        dxdt = vx
        dydt = vy
        dvxdt = -(self.k / self.mass) * vx * v
        dvydt = self.g - (self.k / self.mass) * vy * v

        return [dxdt, dydt, dvxdt, dvydt]

    def euler_method(self, initial_state, t_span, dt):
        """simple Euler method for solving the ODE"""
        n_steps = int(t_span / dt)
        times = np.linspace(0, t_span, n_steps)
        states = np.zeros((n_steps, 4))
        states[0] = initial_state

        for i in range(1, n_steps):
            derivatives = self.ball_motion_ode(times[i - 1], states[i - 1])
            states[i] = states[i - 1] + np.array(derivatives) * dt

            #check if ball hits ground
            if states[i, 1] >= ground_level:
                return times[:i + 1], states[:i + 1]

        return times, states

    def rk4_method(self, initial_state, t_span, dt):
        """standard RK4 method for solving the ODE"""
        n_steps = int(t_span / dt)
        times = np.linspace(0, t_span, n_steps)
        states = np.zeros((n_steps, 4))
        states[0] = initial_state

        for i in range(1, n_steps):
            t = times[i - 1]
            y = states[i - 1]

            k1 = np.array(self.ball_motion_ode(t, y))
            k2 = np.array(self.ball_motion_ode(t + dt / 2, y + dt / 2 * k1))
            k3 = np.array(self.ball_motion_ode(t + dt / 2, y + dt / 2 * k2))
            k4 = np.array(self.ball_motion_ode(t + dt, y + dt * k3))

            states[i] = y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

            #check if ball hits ground
            if states[i, 1] >= ground_level:
                return times[:i + 1], states[:i + 1]

        return times, states

    def adaptive_rk4(self, initial_state, t_span, dt_min=0.001, dt_max=0.1, tol=1e-6):
        """adaptive step-size RK4 method with error control"""
        t = 0
        state = np.array(initial_state)
        times = [t]
        states = [state]
        dt = dt_max

        while t < t_span:
            #prevent overshooting the end time
            if t + dt > t_span:
                dt = t_span - t

            #two steps of size dt/2
            k1_half = np.array(self.ball_motion_ode(t, state))
            k2_half = np.array(self.ball_motion_ode(t + dt / 4, state + dt / 4 * k1_half))
            k3_half = np.array(self.ball_motion_ode(t + dt / 4, state + dt / 4 * k2_half))
            k4_half = np.array(self.ball_motion_ode(t + dt / 2, state + dt / 2 * k3_half))
            state_half = state + (dt / 12) * (k1_half + 2 * k2_half + 2 * k3_half + k4_half)

            k1 = np.array(self.ball_motion_ode(t + dt / 2, state_half))
            k2 = np.array(self.ball_motion_ode(t + 3 * dt / 4, state_half + dt / 4 * k1))
            k3 = np.array(self.ball_motion_ode(t + 3 * dt / 4, state_half + dt / 4 * k2))
            k4 = np.array(self.ball_motion_ode(t + dt, state_half + dt / 2 * k3))
            state_full = state_half + (dt / 12) * (k1 + 2 * k2 + 2 * k3 + k4)

            #one step of size dt
            k1_single = np.array(self.ball_motion_ode(t, state))
            k2_single = np.array(self.ball_motion_ode(t + dt / 2, state + dt / 2 * k1_single))
            k3_single = np.array(self.ball_motion_ode(t + dt / 2, state + dt / 2 * k2_single))
            k4_single = np.array(self.ball_motion_ode(t + dt, state + dt * k3_single))
            state_single = state + (dt / 6) * (k1_single + 2 * k2_single + 2 * k3_single + k4_single)

            #error estimation
            error = np.max(np.abs(state_full - state_single))

            #adaptive step size control
            dt_new = dt * min(max(0.9 * (tol / error) ** 0.2, 0.1), 2.0)
            dt_new = min(max(dt_new, dt_min), dt_max)

            if error < tol:
                t += dt
                state = state_full
                times.append(t)
                states.append(state)

                #check if ball hits ground
                if state[1] >= ground_level:
                    break

            dt = dt_new

        return np.array(times), np.array(states)

    def predict_trajectory(self, initial_state, t_span, dt=0.01):
        """Predict trajectory using adaptive RK4 method"""
        times, states = self.adaptive_rk4(initial_state, t_span)
        return times, states
class VideoProcessor:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_delay = int(1000 / self.fps)
        self.background = None
        self.positions = []
        self.timestamps = []
        self.last_valid_frame = None

    def detect_ball(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.background is None:
            self.background = gray
            return None

        diff = cv2.absdiff(self.background, gray)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                ((x, y), radius) = cv2.minEnclosingCircle(c)
                return (int(x), int(y))
        return None


def compare_methods(physics, initial_state, t_span, dt=0.01):
    #calculate trajectories using different methods
    t_euler, traj_euler = physics.euler_method(initial_state, t_span, dt)
    t_rk4, traj_rk4 = physics.rk4_method(initial_state, t_span, dt)
    t_adaptive, traj_adaptive = physics.predict_trajectory(initial_state, t_span, dt)

    #plot comparisons
    plt.figure(figsize=(15, 10))

    #position comparison
    plt.subplot(2, 1, 1)
    plt.plot(t_euler, traj_euler[:, 1], 'r-', label='Euler')
    plt.plot(t_rk4, traj_rk4[:, 1], 'g-', label='RK4')
    plt.plot(t_adaptive, traj_adaptive[:, 1], 'b--', label='Adaptive RK4')
    plt.xlabel('Time (s)')
    plt.ylabel('Height (m)')
    plt.title('Height Comparison')
    plt.legend()
    plt.grid(True)

    #velocity comparison
    plt.subplot(2, 1, 2)
    v_euler = np.sqrt(traj_euler[:, 2] ** 2 + traj_euler[:, 3] ** 2)
    v_rk4 = np.sqrt(traj_rk4[:, 2] ** 2 + traj_rk4[:, 3] ** 2)
    v_adaptive = np.sqrt(traj_adaptive[:, 2] ** 2 + traj_adaptive[:, 3] ** 2)

    plt.plot(t_euler, v_euler, 'r-', label='Euler')
    plt.plot(t_rk4, v_rk4, 'g-', label='RK4')
    plt.plot(t_adaptive, v_adaptive, 'b--', label='Adaptive RK4')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Velocity Comparison')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    #calculate errors (using adaptive RK4 as reference)
    min_len = min(len(traj_euler), len(traj_adaptive))
    euler_error = np.mean(np.abs(traj_euler[:min_len] - traj_adaptive[:min_len]))

    min_len = min(len(traj_rk4), len(traj_adaptive))
    rk4_error = np.mean(np.abs(traj_rk4[:min_len] - traj_adaptive[:min_len]))

    print("\nError Analysis:")
    print(f"Euler method average error: {euler_error:.6f}")
    print(f"RK4 method average error: {rk4_error:.6f}")

    return {
        'euler': (t_euler, traj_euler),
        'rk4': (t_rk4, traj_rk4),
        'adaptive_rk4': (t_adaptive, traj_adaptive)
    }

def create_animation(video_path="test_videos/test_6.mp4"):
    try:
        processor = VideoProcessor(video_path)
    except ValueError as e:
        print(f"Error: {e}")
        return

    #initialize physics objects
    physics_detected = BallPhysics()  #for detected ball
    physics_interceptor = BallPhysics(drag_coefficient=0.0)  #for interceptor
    print("Processing video...")

    #set up scaling and ground level
    scaling_factor = 0.01
    global ground_level
    ground_level = processor.height * scaling_factor

    #create display window
    cv2.namedWindow('Animation', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Animation', 800, 600)

    #first pass: process video and detect ball
    frame_count = 0
    processed_frames = []  #store processed frames for replay
    while True:
        ret, frame = processor.cap.read()
        if not ret:
            break

        frame_copy = frame.copy()
        processor.last_valid_frame = frame_copy

        #detect ball position
        pos = processor.detect_ball(frame)
        if pos:
            scaled_pos = (pos[0] * scaling_factor, pos[1] * scaling_factor)
            processor.positions.append(scaled_pos)
            processor.timestamps.append(frame_count / processor.fps)

            #draw detection and trail
            cv2.circle(frame_copy, pos, 10, (0, 255, 0), -1)
            for prev_pos in processor.positions:
                prev_pixel = (int(prev_pos[0] / scaling_factor),
                              int(prev_pos[1] / scaling_factor))
                cv2.circle(frame_copy, prev_pixel, 2, (0, 200, 0), -1)

        processed_frames.append(frame_copy)
        frame_count += 1

    if len(processor.positions) < 3:
        print("Error: Not enough ball positions detected")
        return

    #calculate ball trajectory
    print("Estimating physics parameters...")
    physics_detected.estimate_final_state(processor.positions, processor.timestamps)

    initial_state_detected = [
        physics_detected.final_position[0],
        physics_detected.final_position[1],
        physics_detected.final_velocity[0],
        physics_detected.final_velocity[1]
    ]

    #compare numerical methods
    print("Comparing numerical methods...")
    method_results = compare_methods(physics_detected, initial_state_detected, 5.0)

    #calculate predicted trajectory
    print("Calculating trajectories...")
    t_span_detected = 5.0
    t_future_detected, future_trajectory_detected = physics_detected.predict_trajectory(
        initial_state_detected, t_span_detected)

    if len(t_future_detected) == 0:
        print("Error: Detected ball's trajectory prediction failed.")
        return

    #get landing information
    landing_time = t_future_detected[-1]
    landing_position = future_trajectory_detected[-1][:2]

    #generate random interceptor starting position
    margin = 0.1  # Margin from edges
    interceptor_start_x = random.uniform(
        margin * processor.width * scaling_factor,
        (1 - margin) * processor.width * scaling_factor
    )
    interceptor_start_y = random.uniform(
        margin * processor.height * scaling_factor,
        (1 - margin) * processor.height * scaling_factor
    )

    #calculate interceptor trajectory
    dx = landing_position[0] - interceptor_start_x
    dy = landing_position[1] - interceptor_start_y - 0.5 * physics_interceptor.g * landing_time ** 2
    v0x = dx / landing_time
    v0y = dy / landing_time

    interceptor_initial_state = [interceptor_start_x, interceptor_start_y, v0x, v0y]
    t_span_interceptor = landing_time
    t_future_interceptor, interceptor_trajectory = physics_interceptor.predict_trajectory(
        interceptor_initial_state, t_span_interceptor)

    #synchronize trajectories
    min_length = min(len(future_trajectory_detected), len(interceptor_trajectory))
    future_trajectory_detected = future_trajectory_detected[:min_length]
    interceptor_trajectory = interceptor_trajectory[:min_length]
    t_future_detected = t_future_detected[:min_length]

    print("Playing animation...")

    #show original video with detection
    for frame in processed_frames:
        cv2.imshow('Animation', frame)
        if cv2.waitKey(processor.frame_delay) & 0xFF == ord('q'):
            break
        sleep(1 / processor.fps)

    #calculate the number of simulation frames needed at the original video's FPS
    simulation_frames = int(landing_time * processor.fps)

    #create interpolated trajectory points to match video FPS
    t_interp = np.linspace(0, landing_time, simulation_frames)

    #interpolate trajectory points
    detected_trajectory_interp = np.zeros((simulation_frames, 4))
    interceptor_trajectory_interp = np.zeros((simulation_frames, 4))

    for i in range(4):  #interpolate x, y, vx, vy
        detected_trajectory_interp[:, i] = np.interp(t_interp, t_future_detected, future_trajectory_detected[:, i])
        interceptor_trajectory_interp[:, i] = np.interp(t_interp, t_future_detected, interceptor_trajectory[:, i])

    #animation of predicted trajectories
    for i in range(simulation_frames):
        frame = processor.last_valid_frame.copy()

        #draw trails
        for j in range(i + 1):
            #detected ball trail (green)
            detected_trail = (
                int(detected_trajectory_interp[j, 0] / scaling_factor),
                int(detected_trajectory_interp[j, 1] / scaling_factor)
            )
            cv2.circle(frame, detected_trail, 2, (0, 200, 0), -1)

            #interceptor trail (blue)
            interceptor_trail = (
                int(interceptor_trajectory_interp[j, 0] / scaling_factor),
                int(interceptor_trajectory_interp[j, 1] / scaling_factor)
            )
            cv2.circle(frame, interceptor_trail, 2, (255, 0, 0), -1)

        #draw current positions
        detected_pos = detected_trajectory_interp[i]
        interceptor_pos = interceptor_trajectory_interp[i]

        #detected ball (green)
        detected_pixel = (
            int(detected_pos[0] / scaling_factor),
            int(detected_pos[1] / scaling_factor)
        )
        cv2.circle(frame, detected_pixel, 10, (0, 255, 0), -1)

        #interceptor (blue)
        interceptor_pixel = (
            int(interceptor_pos[0] / scaling_factor),
            int(interceptor_pos[1] / scaling_factor)
        )
        cv2.circle(frame, interceptor_pixel, 10, (255, 0, 0), -1)

        #draw interceptor starting position (yellow)
        interceptor_start_pixel = (
            int(interceptor_start_x / scaling_factor),
            int(interceptor_start_y / scaling_factor)
        )
        cv2.circle(frame, interceptor_start_pixel, 5, (255, 255, 0), -1)

        #draw predicted landing point (cyan)
        landing_pixel = (
            int(landing_position[0] / scaling_factor),
            int(landing_position[1] / scaling_factor)
        )
        cv2.circle(frame, landing_pixel, 5, (0, 255, 255), -1)

        #add time information
        cv2.putText(frame, f"Time: {t_interp[i]:.2f}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Animation', frame)
        if cv2.waitKey(processor.frame_delay) & 0xFF == ord('q'):
            break
        sleep(1 / processor.fps)  #maintain consistent timing

    #cleanup
    processor.cap.release()
    cv2.destroyAllWindows()

    #print final analysis
    print("\nTrajectory Analysis:")
    print(f"Landing time: {landing_time:.2f} seconds")
    print(f"Landing position: ({landing_position[0]:.2f}, {landing_position[1]:.2f}) meters")
    print(f"Initial velocity: ({physics_detected.final_velocity[0]:.2f}, {physics_detected.final_velocity[1]:.2f}) m/s")
    print(f"Interceptor start: ({interceptor_start_x:.2f}, {interceptor_start_y:.2f}) meters")
if __name__ == "__main__":
    create_animation()