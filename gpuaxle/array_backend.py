"""Array primitives shared by the same executable workbook on every OS."""
import platform
from functools import lru_cache
import numpy as np


class NumpyBackend:
    """Eager CPU arrays; matches the small MLX surface used by TensorSheet."""
    cpu = gpu = 'cpu'

    def __init__(self, module=np):
        self.module = module

    def __getattr__(self, name):
        return getattr(self.module, name)

    @staticmethod
    def set_default_device(device):
        pass

    @staticmethod
    def set_cache_limit(size):
        pass

    @staticmethod
    def clear_cache():
        pass

    @staticmethod
    def eval(value):
        pass  # NumPy operations have already executed.

    def rsqrt(self, value):
        return self.module.reciprocal(self.module.sqrt(value))

    def softmax(self, value, axis=-1):
        weights = self.module.exp(value - self.module.max(value, axis=axis, keepdims=True))
        return weights / weights.sum(axis=axis, keepdims=True)

    def sigmoid(self, value):
        # Stable for both signs, without overflow from exp(-large_negative).
        e = self.module.exp(-self.module.abs(value))
        return self.module.where(value >= 0, 1 / (1 + e), e / (1 + e))


class CudaBackend(NumpyBackend):
    """CuPy keeps weight arrays, attention and matrix products on the GPU."""
    def eval(self, value):
        self.module.cuda.get_current_stream().synchronize()

    def clear_cache(self):
        self.module.get_default_memory_pool().free_all_blocks()


@lru_cache(maxsize=1)
def cuda_module():
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            # Check a real allocation/kernel, not just the presence of the driver.
            cupy.arange(1).sum().item()
            return cupy
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def backend_name(cpu=False):
    if cpu:
        return 'NumPy CPU'
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        return 'MLX Metal'
    return 'CuPy CUDA' if cuda_module() is not None else 'CUDA unavailable'


def array_backend(cpu=False):
    if backend_name(cpu) == 'MLX Metal':
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(128 * 1024 * 1024)
        return mx
    if cpu:
        return NumpyBackend()
    module = cuda_module()
    if module is not None:
        return CudaBackend(module)
    raise ValueError('GPU spreadsheet execution needs an NVIDIA CUDA GPU and CuPy on this platform. Install requirements-cuda.txt and a compatible CUDA toolkit/driver, or explicitly launch with --cpu.')


def to_numpy(value):
    if type(value).__module__.startswith('cupy'):
        return value.get()
    return np.array(value)
