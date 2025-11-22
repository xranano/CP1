# derivatives.py
import numpy as np

def compute_derivatives(positions, times):
    positions = np.array(positions)
    times = np.array(times)
    dt = np.diff(times)

    # First derivative: velocity
    velocity = np.diff(positions, axis=0) / dt[:, None]

    # Second derivative: acceleration
    acceleration = np.diff(velocity, axis=0) / dt[1:, None]

    # Third derivative: jerk
    jerk = np.diff(acceleration, axis=0) / dt[2:, None]

    # Fourth derivative: jounce
    jounce = np.diff(jerk, axis=0) / dt[3:, None]

    return velocity, acceleration, jerk, jounce
