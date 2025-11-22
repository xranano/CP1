import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.cluster import KMeans



def compute_all_derivatives(positions, times):
    positions = np.array(positions)
    times = np.array(times)
    dt = np.diff(times)
    dt = np.append(dt, dt[-1])

    vel = np.gradient(positions, dt, axis=0)

    acc = np.gradient(vel, dt, axis=0)

    jerk = np.gradient(acc, dt, axis=0)

    jounce = np.gradient(jerk, dt, axis=0)

    return vel, acc, jerk, jounce


def edge_detection_gray(img_gray, thresh_low=50):
    gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)

    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad = (grad / grad.max() * 255).astype(np.uint8)

    edges = np.zeros_like(grad, dtype=np.uint8)
    edges[grad > thresh_low] = 255
    return edges



def process_video_two_objects(video_path, k=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    prev_edges = None
    positions_obj1 = []  # ball
    positions_obj2 = []  # feather
    times = []

    start_t = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        time_sec = time.time() - start_t
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        edges = edge_detection_gray(gray, thresh_low=50)

        if prev_edges is not None:
            diff = np.abs(edges.astype(int) - prev_edges.astype(int))
            thresh = np.zeros_like(diff, dtype=np.uint8)
            thresh[diff > 30] = 255

            ys, xs = np.where(thresh > 0)
            if len(xs) > 20:
                points = np.column_stack((xs, ys)).astype(float)

                # Use sklearn kmeans
                km = KMeans(n_clusters=k, n_init=5)
                km.fit(points)

                centers = km.cluster_centers_
                sorted_indices = np.argsort(centers[:, 1])
                centers = centers[sorted_indices]

                # Object 1: Ball
                cx1, cy1 = centers[0]
                positions_obj1.append([cx1, cy1])
                cv2.circle(frame, (int(cx1), int(cy1)), 8, (0, 0, 255), -1)
                cv2.putText(frame, "Ball", (int(cx1)+10, int(cy1)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

                # Object 2: Feather
                cx2, cy2 = centers[1]
                positions_obj2.append([cx2, cy2])
                cv2.circle(frame, (int(cx2), int(cy2)), 8, (0,255,0), -1)
                cv2.putText(frame, "Feather", (int(cx2)+10, int(cy2)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                times.append(time_sec)

        prev_edges = edges.copy()
        cv2.imshow("Tracking Ball and Feather", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(times) < 5:
        print("⚠ Not enough frames tracked — results may look empty.")

    vel1, acc1, jerk1, jounce1 = compute_all_derivatives(positions_obj1, times)
    vel2, acc2, jerk2, jounce2 = compute_all_derivatives(positions_obj2, times)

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
        "times": np.array(times),
    }


# plotting
def plot_comparison(time, data1, data2, ylabel, title,
                    obj1="Ball", obj2="Feather"):

    plt.figure(figsize=(5, 5))


    # plt.subplot(1, 2, 2)
    plt.plot(time, data1[:, 1], 'r-', label=f"{obj1} Y", linewidth=2)
    plt.plot(time, data2[:, 1], 'g-', label=f"{obj2} Y", linewidth=2)
    plt.xlabel("Time [s]")
    plt.ylabel(ylabel + " (Y)")
    plt.title(title + " - Y")
    plt.legend()
    plt.grid()

    plt.show()


result = process_video_two_objects("../data/raw/objects.mp4")

PIXEL_TO_CM = 1 / 50

times = result["times"]

ball = result["ball"]
feather = result["feather"]

ball_pos = ball["positions"] * PIXEL_TO_CM
feather_pos = feather["positions"] * PIXEL_TO_CM

ball_vel = ball["velocity"] * PIXEL_TO_CM
feather_vel = feather["velocity"] * PIXEL_TO_CM

ball_acc = ball["acceleration"] * PIXEL_TO_CM
feather_acc = feather["acceleration"] * PIXEL_TO_CM

ball_jerk = ball["jerk"] * PIXEL_TO_CM
feather_jerk = feather["jerk"] * PIXEL_TO_CM

ball_jounce = ball["jounce"] * PIXEL_TO_CM
feather_jounce = feather["jounce"] * PIXEL_TO_CM


plot_comparison(times, ball_pos, feather_pos,
                "Position [cm]", "Position")

plot_comparison(times, ball_vel, feather_vel,
                "Velocity [cm/s]", "Velocity")

plot_comparison(times, ball_acc, feather_acc,
                "Acceleration [cm/s²]", "Acceleration")

plot_comparison(times, ball_jerk, feather_jerk,
                "Jerk [cm/s³]", "Jerk")

plot_comparison(times, ball_jounce, feather_jounce,
                "Jounce [cm/s⁴]", "Jounce")


plt.figure(figsize=(8, 6))
plt.plot(ball_pos[:, 0], ball_pos[:, 1], 'r.-', label="Ball")
plt.plot(feather_pos[:, 0], feather_pos[:, 1], 'g.-', label="Feather")
plt.ylabel("Y [cm]")
plt.title("Trajectory")
plt.legend()
plt.gca().invert_yaxis()
plt.grid()
plt.show()
