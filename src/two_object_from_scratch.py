import cv2
import numpy as np
import matplotlib.pyplot as plt

from derivatives import compute_derivatives
from clustering import kmeans_manual


# Optimized edge detection using OpenCV
def edge_detection_gray(img_gray, thresh_low=50):
    h, w = img_gray.shape
    img_pad = np.pad(img_gray, 1, mode='edge')

    # Extract all 3x3 neighborhoods at once
    windows = np.lib.stride_tricks.as_strided(
        img_pad,
        shape=(h, w, 3, 3),
        strides=img_pad.strides + img_pad.strides
    )

    sobel_x = np.array([[-1,  0,  1],
                        [-2,  0,  2],
                        [-1,  0,  1]])

    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]])

    gx = (windows * sobel_x).sum(axis=(2, 3))
    gy = (windows * sobel_y).sum(axis=(2, 3))

    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad = (grad / grad.max() * 255).astype(np.uint8)

    edges = np.zeros_like(grad, dtype=np.uint8)
    edges[grad > thresh_low] = 255

    return edges


# Video processing for two objects (vertical arrangement)
def process_video_two_objects(video_path, k=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    prev_edges = None
    positions_obj1 = []  # ball
    positions_obj2 = []  # feather
    times = []
    t = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t += 1
        time_sec = t / cap.get(cv2.CAP_PROP_FPS)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        edges = edge_detection_gray(gray, thresh_low=50)

        if prev_edges is not None:
            diff = np.abs(edges.astype(int) - prev_edges.astype(int))
            thresh = np.zeros_like(diff, dtype=np.uint8)
            thresh[diff > 30] = 255

            ys, xs = np.where(thresh > 0)
            if len(xs) > 20:  # Need enough points for 2 clusters
                points = np.column_stack((xs, ys)).astype(np.float32)

                # k-means with k=2 for two objects
                labels, centers = kmeans_manual(points, k=k, iterations=10)

                # Sort centers by y-coordinate (top to bottom)
                # Ball is typically on top, feather on bottom
                sorted_indices = np.argsort(centers[:, 1])
                centers = centers[sorted_indices]

                # Object 1: Ball (top)
                cx1, cy1 = centers[0]
                positions_obj1.append([cx1, cy1])
                cv2.circle(frame, (int(cx1), int(cy1)), 8, (0, 0, 255), -1)  # Red
                cv2.putText(frame, "Ball", (int(cx1) + 10, int(cy1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Object 2: Feather (bottom)
                cx2, cy2 = centers[1]
                positions_obj2.append([cx2, cy2])
                cv2.circle(frame, (int(cx2), int(cy2)), 8, (0, 255, 0), -1)  # Green
                cv2.putText(frame, "Feather", (int(cx2) + 10, int(cy2) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                times.append(time_sec)

        prev_edges = edges.copy()
        cv2.imshow("Tracking Ball and Feather", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Compute derivatives for both objects
    vel1, acc1, jerk1, jounce1 = compute_derivatives(positions_obj1, times)
    vel2, acc2, jerk2, jounce2 = compute_derivatives(positions_obj2, times)

    return {
        "ball": {
            "positions": np.array(positions_obj1),
            "velocity": vel1,
            "acceleration": acc1,
            "jerk": jerk1,
            "jounce": jounce1,
        },
        "feather": {
            "positions": np.array(positions_obj2),
            "velocity": vel2,
            "acceleration": acc2,
            "jerk": jerk2,
            "jounce": jounce2,
        },
        "times": np.array(times)
    }


# plot
result = process_video_two_objects("../data/raw/objects.mp4", k=2)

PIXEL_TO_CM = 1 / 50

# Extract data for both objects
times_pos = result["times"]
times_vel = times_pos[1:]
times_acc = times_pos[2:]
times_jerk = times_pos[3:]
times_jounce = times_pos[4:]

# Convert to cm
ball_pos = result["ball"]["positions"] * PIXEL_TO_CM
ball_vel = result["ball"]["velocity"] * PIXEL_TO_CM
ball_acc = result["ball"]["acceleration"] * PIXEL_TO_CM
ball_jerk = result["ball"]["jerk"] * PIXEL_TO_CM
ball_jounce = result["ball"]["jounce"] * PIXEL_TO_CM

feather_pos = result["feather"]["positions"] * PIXEL_TO_CM
feather_vel = result["feather"]["velocity"] * PIXEL_TO_CM
feather_acc = result["feather"]["acceleration"] * PIXEL_TO_CM
feather_jerk = result["feather"]["jerk"] * PIXEL_TO_CM
feather_jounce = result["feather"]["jounce"] * PIXEL_TO_CM


# Plotting function for comparing both objects
def plot_comparison(time, data1, data2, ylabel, title, obj1_name="Ball", obj2_name="Feather"):
    plt.figure(figsize=(5, 5))


    plt.plot(time, data1[:, 1], label=f"{obj1_name} Y", color='red', linewidth=2)
    plt.plot(time, data2[:, 1], label=f"{obj2_name} Y", color='green', linewidth=2)
    plt.xlabel("Time [s]")
    plt.ylabel(f"{ylabel} (Y)")
    plt.title(f"{title} - Y Component")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


plot_comparison(times_pos, ball_pos, feather_pos, "Position [cm]", "Position Comparison")
plot_comparison(times_vel, ball_vel, feather_vel, "Velocity [cm/s]", "Velocity Comparison")
plot_comparison(times_acc, ball_acc, feather_acc, "Acceleration [cm/s²]", "Acceleration Comparison")
plot_comparison(times_jerk, ball_jerk, feather_jerk, "Jerk [cm/s³]", "Jerk Comparison")
plot_comparison(times_jounce, ball_jounce, feather_jounce, "Jounce [cm/s⁴]", "Jounce Comparison")

plt.figure(figsize=(10, 6))
plt.plot(ball_pos[:, 0], ball_pos[:, 1], 'r.-', label='Ball', linewidth=2, markersize=4)
plt.plot(feather_pos[:, 0], feather_pos[:, 1], 'g.-', label='Feather', linewidth=2, markersize=4)
plt.ylabel("Y Position [cm]")
plt.title("Trajectory Comparison")
plt.legend()
plt.grid(True)
plt.gca().invert_yaxis()  # Invert Y to match image coordinates
plt.axis('equal')
plt.show()