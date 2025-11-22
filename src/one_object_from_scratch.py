import cv2
import numpy as np
import matplotlib.pyplot as plt

from derivatives import compute_derivatives
from clustering import kmeans_manual

# From-scratch edge detection

def edge_detection_gray(img_gray, thresh_low=50):
    h, w = img_gray.shape
    img_pad = np.pad(img_gray, 1, mode='edge')

    # extract all 3x3 neighborhoods at once
    windows = np.lib.stride_tricks.as_strided(
        img_pad,
        shape=(h, w, 3, 3),
        strides=img_pad.strides + img_pad.strides
    )

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    gx = (windows * sobel_x).sum(axis=(2, 3))
    gy = (windows * sobel_y).sum(axis=(2, 3))

    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad = (grad / grad.max() * 255).astype(np.uint8)

    edges = np.zeros_like(grad, dtype=np.uint8)
    edges[grad > thresh_low] = 255
    return edges

# Video processing
def process_video_from_scratch(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    prev_edges = None
    positions = []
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
            if len(xs) > 10:
                points = np.column_stack((xs, ys)).astype(np.float32)

                # From-scratch k-means
                labels, centers = kmeans_manual(points, k=1, iterations=10)

                cx, cy = centers[0]
                positions.append([cx, cy])
                times.append(time_sec)
                cv2.circle(frame, (int(cx), int(cy)), 5, (0,0,255), -1)

        prev_edges = edges.copy()
        cv2.imshow("Tracking Feather From Scratch", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    velocity, acceleration, jerk, jounce = compute_derivatives(positions, times)

    return {
        "positions": np.array(positions),
        "velocity": velocity,
        "acceleration": acceleration,
        "jerk": jerk,
        "jounce": jounce,
        "times": np.array(times)
    }


# plotting
result = process_video_from_scratch("../data/raw/feather.mp4")

PIXEL_TO_CM = 1 / 50

# Extract and convert data
positions = result["positions"] * PIXEL_TO_CM
velocity = result["velocity"] * PIXEL_TO_CM
acceleration = result["acceleration"] * PIXEL_TO_CM
jerk = result["jerk"] * PIXEL_TO_CM
jounce = result["jounce"] * PIXEL_TO_CM

times_vel = result["times"][1:]
times_acc = result["times"][2:]
times_jerk = result["times"][3:]
times_jounce = result["times"][4:]

fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

# Speed (velocity)
axes[0].plot(times_vel, velocity[:,0], label="X")
axes[0].plot(times_vel, velocity[:,1], label="Y")
axes[0].set_ylabel("Velocity [cm/s]")
axes[0].set_title("Feather Velocity")
axes[0].legend()
axes[0].grid(True)

# Acceleration
axes[1].plot(times_acc, acceleration[:,0], label="X")
axes[1].plot(times_acc, acceleration[:,1], label="Y")
axes[1].set_ylabel("Acceleration [cm/s²]")
axes[1].set_title("Feather Acceleration")
axes[1].legend()
axes[1].grid(True)

# Jerk
axes[2].plot(times_jerk, jerk[:,0], label="X")
axes[2].plot(times_jerk, jerk[:,1], label="Y")
axes[2].set_ylabel("Jerk [cm/s³]")
axes[2].set_title("Feather Jerk")
axes[2].legend()
axes[2].grid(True)

# Jounce
axes[3].plot(times_jounce, jounce[:,0], label="X")
axes[3].plot(times_jounce, jounce[:,1], label="Y")
axes[3].set_xlabel("Time [s]")
axes[3].set_ylabel("Jounce [cm/s⁴]")
axes[3].set_title("Feather Jounce")
axes[3].legend()
axes[3].grid(True)

plt.tight_layout()
plt.show()