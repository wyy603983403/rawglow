"""CUDA operations for the existing look's large blurs and OKLab transforms."""

from time import perf_counter

import numpy as np

from . import look

POLICY = 'torch-fft-oklab-fp32-v1'
MIN_SIGMA = 16.0


class CudaColour:
    def __init__(self, device_id):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('CUDA look requires a CUDA-enabled PyTorch installation') from exc
        if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
            raise RuntimeError(f'CUDA look requires a working PyTorch CUDA device cuda:{device_id}')
        self.torch = torch
        self.device = torch.device(f'cuda:{device_id}')
        torch.backends.cuda.matmul.allow_tf32 = False
        self._m1, self._m2, self._m1i, self._m2i = (
            self._tensor(m) for m in (look._M1, look._M2, look._M1I, look._M2I))
        self.record = {'strategy': POLICY, 'device': str(self.device), 'gpu_gaussian_min_sigma': MIN_SIGMA}
        self.start_image()

    def start_image(self):
        self._kernels = {}
        self._seconds = dict.fromkeys(('large_gaussian', 'to_oklab', 'from_oklab'), 0.0)
        self._calls = dict.fromkeys(self._seconds, 0)

    def audit(self):
        return {**self.record, 'stage_seconds': dict(self._seconds), 'calls': dict(self._calls)}

    def _tensor(self, array):
        return self.torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32), device=self.device)

    def _download(self, name, started, result):
        result = result.cpu().numpy()
        self._seconds[name] += perf_counter() - started
        self._calls[name] += 1
        return result

    def to_lab(self, array):
        started = perf_counter()
        lms = (self._tensor(array).clamp_min(0) @ self._m1.T).clamp_min(0).pow(1 / 3)
        return self._download('to_oklab', started, lms @ self._m2.T)

    def to_linear(self, array):
        started = perf_counter()
        lms = self._tensor(array) @ self._m2i.T
        return self._download('from_oklab', started, (lms * lms * lms) @ self._m1i.T)

    def _blur_axis(self, plane, sigma, radius):
        import cv2

        torch = self.torch
        width = plane.shape[-1]
        indices = torch.arange(-radius, width + radius, device=self.device).remainder(2 * width)
        indices = torch.where(indices < width, indices, 2 * width - 1 - indices)
        expanded = plane.index_select(-1, indices).contiguous()
        fft_size = 1 << (width + 4 * radius - 1).bit_length()
        key = (fft_size, sigma)
        kernel = self._kernels.get(key)
        if kernel is None:
            coefficients = cv2.getGaussianKernel(2 * radius + 1, sigma, cv2.CV_32F).ravel()
            kernel = self._kernels[key] = torch.fft.rfft(self._tensor(coefficients), n=fft_size)
        convolved = torch.fft.irfft(torch.fft.rfft(expanded, n=fft_size) * kernel, n=fft_size)
        return convolved[..., 2 * radius:2 * radius + width].contiguous()

    def gaussian(self, plane, sigma):
        if sigma < MIN_SIGMA:
            return look._gauss(plane, sigma)
        started = perf_counter()
        radius = (round(8 * sigma + 1) | 1) // 2
        result = self._blur_axis(self._tensor(plane), sigma, radius)
        result = self._blur_axis(result.T, sigma, radius)
        return self._download('large_gaussian', started, result.T.contiguous())
