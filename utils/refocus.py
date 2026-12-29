"""Physics-based refocusing (angular spectrum method). No neural network."""
import numpy as np
from PIL import Image

PIXEL, WAVELENGTH = 4.65e-6, 6.6e-7  # metres, from the training config


def refocus(image, distance_mm):
    h = np.asarray(image.convert("L"), np.float32) / 255.0
    rows, cols = h.shape
    pad = max(rows, cols) // 2
    field = np.pad(h - h.mean(), pad, mode="reflect")
    fy = np.fft.fftfreq(field.shape[0], PIXEL)[:, None]
    fx = np.fft.fftfreq(field.shape[1], PIXEL)[None, :]
    arg = np.maximum(1 - (WAVELENGTH * fx) ** 2 - (WAVELENGTH * fy) ** 2, 0)
    H = np.exp(-2j * np.pi * distance_mm * 1e-3 / WAVELENGTH * np.sqrt(arg))
    out = np.abs(np.fft.ifft2(np.fft.fft2(field) * H) + h.mean())[pad:pad + rows, pad:pad + cols]
    lo, hi = np.percentile(out, (0.5, 99.5))
    return Image.fromarray((np.clip((out - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8))
