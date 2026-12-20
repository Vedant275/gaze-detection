class GazeSmoother:
    def __init__(self, alpha=0.2):
        """
        Exponential Moving Average filter to smooth gaze predictions.
        :param alpha: Smoothing factor between 0 and 1. 
                      Lower = smoother but more delayed.
                      Higher = more responsive but more jittery.
        """
        self.alpha = alpha
        self.prev_x = None
        self.prev_y = None

    def smooth(self, x, y):
        if self.prev_x is None or self.prev_y is None:
            self.prev_x = x
            self.prev_y = y
            return x, y

        # Apply EMA formula
        smoothed_x = self.alpha * x + (1 - self.alpha) * self.prev_x
        smoothed_y = self.alpha * y + (1 - self.alpha) * self.prev_y

        self.prev_x = smoothed_x
        self.prev_y = smoothed_y

        return smoothed_x, smoothed_y
