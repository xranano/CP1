import cv2
import numpy as np
import derivatives

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    prev_edges = None
    positions = []
    times = []
    t = 0


    #checking each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t += 1
        time_sec = t / cap.get(cv2.CAP_PROP_FPS)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        grad = np.sqrt(gx ** 2 + gy ** 2)
        grad = (grad / grad.max() * 255).astype(np.uint8)

        edges = np.zeros_like(grad)
        edges[grad > 50] = 255

        #shows edges for debugging
        # white pixels show movement. black - no movement (background)
        # cv2.imshow("Edges", edges)

        if prev_edges is not None:
            diff = cv2.absdiff(edges, prev_edges)
            _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

            ys, xs = np.where(thresh > 0)

            if len(xs) > 10:
                # k-means clustering
                points = np.column_stack((xs, ys)).astype(np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

                k = 1  # main cluster
                _, labels, centers = cv2.kmeans(points, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

                # Draw cluster centers (blue), for this video we should not see any because we only have one cluster
                for c in centers:
                    cv2.circle(frame, (int(c[0]), int(c[1])), 5, (255, 0, 0), -1)

                # Take centroid for tracking (red dot)
                cx, cy = centers[0]
                positions.append([cx, cy])
                times.append(time_sec)
                cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

        prev_edges = edges.copy()
        cv2.imshow("Tracking Feather with Clusters", frame)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Calculate derivatives
    velocity, acceleration, jerk, jounce = derivatives.compute_derivatives(positions, times)

    return {
        "positions": np.array(positions),
        "velocity": velocity,
        "acceleration": acceleration,
        "jerk": jerk,
        "jounce": jounce,
        "times": np.array(times)
    }



result = process_video("../data/raw/feather.mp4")

print("Positions:", result["positions"].shape)
print("Velocity:", result["velocity"].shape)
print("Acceleration:", result["acceleration"].shape)
print("Jerk:", result["jerk"].shape)
print("Jounce:", result["jounce"].shape)

import matplotlib.pyplot as plt
import numpy as np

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

# plotting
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