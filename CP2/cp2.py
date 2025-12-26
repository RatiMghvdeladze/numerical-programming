import cv2
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt


def create_masks(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    lower_orange = np.array([5, 100, 100])
    upper_orange = np.array([25, 255, 255])
    orange_mask = cv2.inRange(hsv, lower_orange, upper_orange)

    return green_mask, orange_mask


def find_ball(orange_mask):
    contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 100:
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return (cx, cy), cv2.contourArea(largest_contour)
    return None, 0


def ball_motion_ode(state, t, mass, drag_coef):
# ODE system for ball motion state = [x, y, vx, vy]
    x, y, vx, vy = state
    g = 9.81

    # acceleration due to drag and gravity
    ax = -drag_coef * vx / mass
    ay = -g - drag_coef * vy / mass

    return [vx, vy, ax, ay]

def physics_calculation(points, times, pixel_to_meter=0.01):
    if len(points) < 2:
        return None, None, None, None

    velocities = []
    for i in range(1, len(points)):
        dx = (points[i][0] - points[i - 1][0]) * pixel_to_meter
        dy = (points[i][1] - points[i - 1][1]) * pixel_to_meter
        dt = times[i] - times[i - 1]
        if dt > 0:
            v = np.sqrt(dx * dx + dy * dy) / dt
            velocities.append(v)

    # calculating mass
    g = 9.81
    if len(velocities) > 1:
        v_avg = np.mean(velocities)
        height_change = abs(points[-1][1] - points[0][1]) * pixel_to_meter
        time_total = times[-1] - times[0]
        mass = (2 * height_change * g) / (v_avg * v_avg)

        # calculate drag coefficient
        drag_coef = mass * g / (v_avg * v_avg)

        # converting points to meters
        points_meters = [(p[0] * pixel_to_meter, p[1] * pixel_to_meter) for p in points]

        # initial conditions for ODE
        x0 = points_meters[0][0]
        y0 = points_meters[0][1]
        vx0 = (points_meters[1][0] - points_meters[0][0]) / (times[1] - times[0])
        vy0 = (points_meters[1][1] - points_meters[0][1]) / (times[1] - times[0])

        initial_state = [x0, y0, vx0, vy0]

        # solve ODE
        solution = odeint(ball_motion_ode, initial_state, times, args=(mass, drag_coef))

        return velocities, mass, drag_coef, solution

    return velocities, None, None, None


def main():
    cap = cv2.VideoCapture("basketball.mov")
    if not cap.isOpened():
        print("Error: Could not open video")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, fps, (frame_width * 2, frame_height))  # double width for side by side

    trajectory_points = []
    times = []
    pixel_to_meter = 0.01
    ode_solution = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # create analysis frame
        analysis_frame = frame.copy()  # copy the original frame to keep the background



        green_mask, orange_mask = create_masks(frame)
        ball_center, area = find_ball(orange_mask)
        current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if ball_center:
            trajectory_points.append(ball_center)
            times.append(current_time)

            velocities, mass, drag_coef, solution = physics_calculation(trajectory_points, times)

            # draw measured trajectory
            cv2.circle(frame, ball_center, 5, (0, 255, 0), -1)
            if len(trajectory_points) > 1:
                for i in range(1, len(trajectory_points)):
                    cv2.line(frame, trajectory_points[i - 1], trajectory_points[i],
                             (0, 0, 255), 2)

            # draw ODE predicted trajectory on analysis frame
            if solution is not None:
                for i in range(1, len(solution)):
                    pt1 = (int(solution[i - 1, 0] / pixel_to_meter), int(solution[i - 1, 1] / pixel_to_meter))
                    pt2 = (int(solution[i, 0] / pixel_to_meter), int(solution[i, 1] / pixel_to_meter))
                    cv2.line(analysis_frame, pt1, pt2, (255, 0, 0), 2)

            # display velocity
            if velocities:
                # measured velocity
                measured_vel = velocities[-1]
                measured_text = f"Measured V: {measured_vel:.2f} m/s"
                cv2.putText(frame, measured_text,
                            (frame_width - 300, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                # ODE velocity if available
                if solution is not None:
                    ode_vx = solution[-1, 2]
                    ode_vy = solution[-1, 3]
                    ode_v = np.sqrt(ode_vx ** 2 + ode_vy ** 2)
                    ode_text = f"ODE V: {ode_v:.2f} m/s"
                    cv2.putText(analysis_frame, ode_text,
                                (frame_width - 300, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # combine frames side by side
        combined_frame = np.hstack((frame, analysis_frame))

        # write the combined frame
        out.write(combined_frame)

        # showing frames
        cv2.imshow("Real Tracking", frame)
        cv2.imshow("ODE Prediction", analysis_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # print final result
    if trajectory_points:
        _, final_mass, final_drag, _ = physics_calculation(trajectory_points, times)
        if final_mass:
            print("\nPhysics Analysis Results:")
            print(f"Estimated Mass: {final_mass:.3f} kg")
            print(f"Estimated Drag Coefficient: {final_drag:.3f}")
            if velocities:
                print(f"Average Velocity: {np.mean(velocities):.2f} m/s")
                print(f"Max Velocity: {max(velocities):.2f} m/s")

            # plot comparison
            plt.figure(figsize=(12, 6))

            # plot measured trajectory
            points_meters = np.array(trajectory_points) * pixel_to_meter
            plt.plot(points_meters[:, 0], points_meters[:, 1], 'r.', label='Measured')

            # plot ODE trajectory
            if ode_solution is not None:
                plt.plot(ode_solution[:, 0], ode_solution[:, 1], 'b-', label='ODE Prediction')

            plt.xlabel('X Position (m)')
            plt.ylabel('Y Position (m)')
            plt.title('Ball Trajectory: Measured vs ODE Prediction')
            plt.legend()
            plt.grid(True)
            plt.savefig('trajectory_comparison.png')

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()