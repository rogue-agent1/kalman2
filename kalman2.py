#!/usr/bin/env python3
"""1D Kalman filter — zero deps."""
import random, math

class KalmanFilter1D:
    def __init__(self, x0=0, p0=1, q=0.1, r=1):
        self.x = x0  # state estimate
        self.p = p0  # estimate covariance
        self.q = q   # process noise
        self.r = r   # measurement noise
    def predict(self, u=0):
        self.x = self.x + u
        self.p = self.p + self.q
    def update(self, z):
        k = self.p / (self.p + self.r)  # Kalman gain
        self.x = self.x + k * (z - self.x)
        self.p = (1 - k) * self.p
        return self.x, k
    def filter(self, measurements):
        estimates = []
        for z in measurements:
            self.predict()
            x, _ = self.update(z)
            estimates.append(x)
        return estimates

def test():
    random.seed(42)
    # True position moves linearly, noisy measurements
    true_pos = [i * 0.5 for i in range(50)]
    measurements = [t + random.gauss(0, 2) for t in true_pos]
    kf = KalmanFilter1D(x0=0, p0=10, q=0.01, r=4)
    estimates = kf.filter(measurements)
    # Filtered should be closer to truth than raw measurements
    raw_err = sum((m-t)**2 for m,t in zip(measurements, true_pos))/len(true_pos)
    filt_err = sum((e-t)**2 for e,t in zip(estimates, true_pos))/len(true_pos)
    assert filt_err < raw_err, f"Filter should improve: {filt_err} >= {raw_err}"
    print(f"Raw MSE: {raw_err:.3f}, Filtered MSE: {filt_err:.3f}")
    print(f"Improvement: {(1-filt_err/raw_err)*100:.1f}%")
    print("All tests passed!")

if __name__ == "__main__": test()
