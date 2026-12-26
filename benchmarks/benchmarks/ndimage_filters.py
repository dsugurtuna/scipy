import numpy as np

from .common import Benchmark, safe_import

with safe_import():
    from scipy.ndimage import median_filter


class MedianFilter(Benchmark):
    param_names = ['shape_and_size', 'dtype']
    params = [
        [((512, 512), 3), ((512, 512), 5), ((512, 512), 11), ((512, 512), 51),
         ((64, 64, 64), 3), ((64, 64, 64), 7)],
        ['uint8', 'float32', 'float64']
    ]

    def setup(self, shape_and_size, dtype):
        shape, self.size = shape_and_size
        rng = np.random.default_rng(1723487612)
        self.x = rng.normal(128, 20, shape).clip(0, 255).astype(dtype)

    def time_median_filter(self, shape_and_size, dtype):
        median_filter(self.x, size=self.size)

    def peakmem_median_filter(self, shape_and_size, dtype):
        median_filter(self.x, size=self.size)
