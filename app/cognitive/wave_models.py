"""Bounded NumPy models for the shared simulation, slider and voice pipeline."""
import re

import numpy as np

from .grounded_requests import fold


def _trace(data, y, scale, color="#66e1d4"):
    x = np.linspace(40, 860, len(data))
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y - data * scale, strict=True))
    return f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{points}"/>'


def _label(y, text):
    return f'<text x="40" y="{y}" font-size="16" fill="#e4edf5">{text}</text>'


def _svg(height, body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" width="100%"><rect width="900" height="{height}" fill="#07141c"/>{body}</svg>'


def compile_wave(spec, sid, overrides):
    kind = spec["engine"]
    q = fold(spec.get("prompt", ""))
    values = {p["key"]: p["value"] for p in spec.get("parameters", [])}
    values.update(overrides or {})
    controls = []

    def param(key, label, unit, default, lo, hi, step):
        value = float(values.get(key, default))
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{label} fuera del intervalo {lo} a {hi}")
        controls.append(dict(key=key, label=label, unit=unit, value=value, min=lo, max=hi, step=step))
        return value

    sim = dict(id=sid, kind=kind, engine=kind, viz_type="svg", parameters=controls,
               original_request=spec.get("prompt"), rigor_level="Modelo numérico", running=False)
    if kind == "single_slit":
        a = param("width_um", "Ancho de rendija", "µm", 80, 20, 150, 1) * 1e-6
        lam = param("wavelength_nm", "Longitud de onda", "nm", 550, 380, 750, 1) * 1e-9
        distance = param("distance_m", "Distancia a pantalla", "m", 2, 0.8, 5, 0.05)
        y = np.linspace(-0.06, 0.06, 1201)
        power = np.sinc(a * np.sin(np.arctan(y / distance)) / lam) ** 2
        first = distance * np.tan(np.arcsin(lam / a))
        if not np.isclose(power[600], 1) or not np.allclose(power, power[::-1]):
            raise ValueError("El patrón no superó el control de simetría y normalización")
        band = "".join(
            f'<rect x="{40+i*2}" y="268" width="2.1" height="92" fill="#9affdf" opacity="{v:.4f}"/>'
            for i, v in enumerate(np.sqrt(power[::3]))
        )
        body = (_label(29, "Intensidad normalizada · máximo central = 1")
                + '<path d="M40 215 H860 M450 43 V215" stroke="#364653"/>'
                + _trace(power, 215, 170)
                + _label(250, "Pantalla · brillo en escala de raíz cuadrada (falso color)") + band
                + _label(390, "−60 mm                                           centro                                           +60 mm"))
        return dict(sim, title="Difracción de Fraunhofer · una rendija", discipline="Óptica",
                    summary=f"Primer mínimo a {first*1000:.2f} mm del centro. Iluminación uniforme y monocromática en campo lejano.",
                    computed_metrics={"first_minimum_mm": float(first * 1000), "peak": float(power.max())},
                    governing_equations=["I(y)/I₀ = sinc²(π a sin(θ)/λ),   sinc(x) = sin(x)/x", "θ = arctan(y/L)"],
                    svg=_svg(410, body), validation_status="Simetría y máximo central comprobados")

    seconds = re.search(r"\b(\d+(?:[.,]\d+)?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez)\s*(?:segundos?|s)\b", q)
    raw = seconds[1].replace(",", ".") if seconds else "6"
    words = "cero uno dos tres cuatro cinco seis siete ocho nueve diez".split()
    duration = param("duration", "Duración", "s", words.index(raw) if raw in words else float(raw), 1, 20, 0.1)
    start = param("f0", "Frecuencia inicial", "Hz", 3, 1, 45, 1)
    end = param("f1", "Frecuencia final", "Hz", 36, 1, 45, 1)
    sigma = param("sigma", "Ancho de envolvente", "s", duration / 4, 0.1, 10, 0.05)
    reverse = bool(param("reverse", "Invertir tiempo", "", 0, 0, 1, 1))
    overlay = bool(param("overlay", "Conservar original", "", 0, 0, 1, 1))
    play = bool(param("play", "Reproducir", "", 0, 0, 1, 1))
    order = 2 if "cuadratic" in q else 1
    fs = 128
    t = np.arange(round(duration * fs)) / fs
    # Integrate f(t) before computing the carrier. Multiplying f(t) by t changes the sweep.
    phase = 2*np.pi*(start*t + (end-start)*t*(t/duration)**order/(order+1))
    original = np.cos(phase) * np.exp(-0.5*((t-duration/2)/sigma)**2)
    signal = original[::-1] if reverse else original
    mag = np.abs(np.fft.rfft(signal))
    residual = float(np.max(np.abs(mag - np.abs(np.fft.rfft(original)))))
    if residual > 1e-8:
        raise ValueError("La inversión no conservó el espectro de magnitud")
    window = np.hanning(64)
    padded = np.pad(signal, (32, 32))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 64)[::max(1, len(t)//120)]
    stft = np.abs(np.fft.rfft(frames*window, axis=1))
    levels = np.clip(1 + 20*np.log10(np.maximum(stft/stft.max(), 1e-6))/48, 0, 1)
    dx = 820/len(frames)
    image = "".join(
        f'<rect x="{40+i*dx:.2f}" y="{557-j*5}" width="{dx+0.2:.2f}" height="5.2" fill="#ffc563" opacity="{v:.2f}"/>'
        for i, row in enumerate(levels) for j, v in enumerate(row) if v > 0.02
    )
    compare = reverse and overlay
    body = (_label(26, f"Señal · 0 a {duration:g} s · " + ("invertida en turquesa" if reverse else "original")
                   + (" · original en rosa" if compare else ""))
            + (_trace(original, 112, 72, "#ff82ae") if compare else "")
            + _trace(signal, 112, 72)
            + _label(216, "Magnitud FFT normalizada · 0 a 64 Hz")
            + _trace(mag, 349, 119/mag.max())
            + _label(383, f"Espectrograma · 0 a {duration:g} s · 0 a 64 Hz ↑ · rango de 48 dB")
            + image)
    title = "Barrido " + ("cuadrático" if order == 2 else "lineal") + " con envolvente gaussiana"
    return dict(sim, title=title, discipline="Señales", svg=_svg(580, body),
                summary=f"{duration:g} segundos. " + ("Comparación con la señal original." if compare else
                         "Tiempo invertido." if reverse else f"Frecuencia de {start:g} a {end:g} Hz."),
                governing_equations=[f"f(t) = f₀ + (f₁ − f₀)(t/T)^{order}", "x(t) = exp(−(t−T/2)²/(2σ²)) cos(2π ∫₀ᵗ f(u) du)"],
                running=play, playback={"kind":"signal_scan", "duration":duration},
                validation_status="Magnitud comprobada bajo inversión temporal" if reverse else "FFT y espectrograma calculados",
                computed_metrics={"order":order, "samples":len(t), "sample_rate":fs, "reversal_difference":residual,
                                  "stft_peak_hz":(2*np.argmax(stft, axis=1)).tolist()})
