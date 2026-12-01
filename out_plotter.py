import csv
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass
from scipy import signal


class NEWFilter:
    """Zero-phase Butterworth low-pass (forward-backward). OFFLINE ONLY.

    Same constructor and method names as the original BiQuadFilter, but the
    filtering is non-causal: each output sample depends on the whole block.

    Attributes:
        cutoff: Cutoff frequency (Hz).
        resonance: Ignored (kept for interface compatibility).
        order: Order of each single pass (the effective response is |H|^2).
        sos: Second-order sections of one pass.
    """

    def __init__(
        self,
        sample_rate: float,
        cutoff_frequency: float,
        resonance: float = 0.707,
        order: int = 4,
        compensate_cutoff: bool = True,
    ) -> None:
        """
        Args:
            sample_rate: Sampling rate (Hz).
            cutoff_frequency: Desired -3 dB frequency (Hz).
            resonance: Ignored.
            order: Order of each pass. Total roll-off is 12 * order dB/octave.
            compensate_cutoff: Forward-backward squares the magnitude, which
                would put -6 dB at the cutoff. If True, the design frequency is
                shifted so the combined response is -3 dB at cutoff_frequency.
        """
        self.cutoff: float = cutoff_frequency
        self.resonance: float = resonance
        self.order: int = int(order)
        self.sos: np.ndarray

        if 0 < cutoff_frequency < 0.499 * sample_rate:
            fc = cutoff_frequency
            if compensate_cutoff:
                fc = fc * (np.sqrt(2) - 1) ** (-1.0 / (2 * self.order))
            self.sos = signal.butter(
                self.order, fc, btype="low", fs=sample_rate, output="sos"
            )
        else:
            self.set_unfiltered()

    def clear_buffer(self) -> None:
        """No internal state (kept for interface compatibility)."""

    def set_unfiltered(self) -> None:
        """Configure the filter as pass-through."""
        self.sos = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])

    def process(self, inp: float) -> float:
        """Not available: zero-phase filtering needs the whole signal."""
        raise NotImplementedError(
            "Zero-phase filtering needs the whole signal; use process_block()."
        )

    def _default_padlen(self) -> int:
        """Padding length: 3 * number of filter taps (same default as SciPy)."""
        ntaps = 2 * self.sos.shape[0] + 1
        ntaps -= min((self.sos[:, 2] == 0).sum(), (self.sos[:, 5] == 0).sum())
        return 3 * int(ntaps)

    def process_block(self, inp: np.ndarray, padlen: int | None = None) -> np.ndarray:
        """Filter a full 1D signal with zero phase (forward-backward).

        Steps:
          1. Extend both ends by odd reflection (reduces edge transients).
          2. Start each pass in steady state for its first sample.
          3. Filter forward, reverse, filter again, reverse back.
          4. Remove the padding.

        Args:
            inp: 1D array with the entire signal (not a chunk of a stream).
            padlen: Samples of edge padding. Defaults to 3 * number of taps.

        Returns:
            1D float array with the filtered signal, same length as the input.
        """
        x = np.asarray(inp, dtype=float).ravel()
        if x.shape[0] == 0:
            return np.empty(0, dtype=float)

        if padlen is None:
            padlen = self._default_padlen()
        if len(x) <= padlen:
            raise ValueError(f"signal too short: need more than {padlen} samples")

        # 1. odd extension around the end points
        left = 2 * x[0] - x[padlen:0:-1]
        right = 2 * x[-1] - x[-2 : -padlen - 2 : -1]
        ext = np.concatenate((left, x, right))

        # 2-3. forward pass, reverse, backward pass, reverse
        zi = signal.sosfilt_zi(self.sos)  # shape (n_sections, 2)
        y, _ = signal.sosfilt(self.sos, ext, zi=zi * ext[0])
        y = y[::-1]
        y, _ = signal.sosfilt(self.sos, y, zi=zi * y[0])
        y = y[::-1]

        # 4. strip padding
        return y[padlen:-padlen]


@dataclass
class BiQuadFilter:
    """Filtro BiQuad de segunda ordem com resposta ressonante configurável.

    Attributes:
        cutoff: Frequência de corte (Hz).
        resonance: Ressonância (Q) desejada.
        a0, a1, a2, a3, a4: Coeficientes normalizados do filtro.
        x1, x2: Amostras de entrada anteriores.
        y1, y2: Amostras de saída anteriores.
    """

    _resonance_peak_offset: float = 1 - 1 / np.sqrt(2)

    def clear_buffer(self) -> None:
        """Zera o estado interno do filtro (histórico de entrada/saída)."""
        self.x1: float = 0.0
        self.x2: float = 0.0
        self.y1: float = 0.0
        self.y2: float = 0.0

    def __init__(
        self, sample_rate: float, cutoff_frequency: float, resonance: float
    ) -> None:
        """Inicializa o filtro e calcula os coeficientes.

        Args:
            sample_rate: Frequência de amostragem (Hz).
            cutoff_frequency: Frequência de corte desejada (Hz).
            resonance: Ressonância (Q) desejada.
        """
        self.cutoff: float = cutoff_frequency
        self.resonance: float = resonance
        self.a0: float = 0.0
        self.a1: float = 0.0
        self.a2: float = 0.0
        self.a3: float = 0.0
        self.a4: float = 0.0

        self.x1: float = 0.0
        self.x2: float = 0.0
        self.y1: float = 0.0
        self.y2: float = 0.0

        if cutoff_frequency < 0.499 * sample_rate:
            # This equation gives the Q value which makes the desired resonance peak.
            # The error of the resultant peak height is less than 3%.
            q: float = resonance - self._resonance_peak_offset / (
                1 + 6 * (resonance - 1)
            )

            w: float = 2 * np.pi * cutoff_frequency / sample_rate
            cosw: float = np.cos(w)
            alpha: float = np.sin(w) / (2 * q)

            b0: float = (1 - cosw) / 2
            b1: float = 1 - cosw
            b2: float = (1 - cosw) / 2
            a0: float = 1 + alpha
            a1: float = -2 * cosw
            a2: float = 1 - alpha
            self._set_coefficients(a0, a1, a2, b0, b1, b2)

    def set_unfiltered(self) -> None:
        """Configura o filtro para pass-through (sem filtragem)."""
        self.a0: float = 1.0
        self.a1: float = 0.0
        self.a2: float = 0.0
        self.a3: float = 0.0
        self.a4: float = 0.0

        self.x1: float = 0.0
        self.x2: float = 0.0
        self.y1: float = 0.0
        self.y2: float = 0.0

    def process(self, inp: float) -> float:
        """Processa uma única amostra através do filtro.

        Args:
            inp: Amostra de entrada.

        Returns:
            A amostra filtrada.
        """
        a0, a1, a2, a3, a4 = self.a0, self.a1, self.a2, self.a3, self.a4
        x1, x2, y1, y2 = self.x1, self.x2, self.y1, self.y2
        output: float = a0 * inp + a1 * x1 + a2 * x2 - a3 * y1 - a4 * y2

        x2 = x1
        x1 = inp
        y2 = y1
        y1 = output

        self.x1, self.x2, self.y1, self.y2 = x1, x2, y1, y2
        return output

    def process_block(self, inp: np.ndarray) -> np.ndarray:
        """Processa um bloco de amostras 1D através do filtro.

        Args:
            inp: Array 1D de amostras de entrada.

        Returns:
            Array 1D ``np.ndarray`` (``dtype=float``) com as amostras filtradas.
        """
        samples = np.asarray(inp, dtype=float).ravel()
        n = samples.shape[0]
        if n == 0:
            return np.empty(0, dtype=float)

        a0, a1, a2, a3, a4 = self.a0, self.a1, self.a2, self.a3, self.a4
        x1, x2, y1, y2 = self.x1, self.x2, self.y1, self.y2
        out = np.empty(n, dtype=float)

        for i in range(n):
            xi = samples[i]
            yi = a0 * xi + a1 * x1 + a2 * x2 - a3 * y1 - a4 * y2
            out[i] = yi
            x2 = x1
            x1 = xi
            y2 = y1
            y1 = yi

        self.x1, self.x2, self.y1, self.y2 = x1, x2, y1, y2
        return out

    def _set_coefficients(
        self, a0: float, a1: float, a2: float, b0: float, b1: float, b2: float
    ) -> None:
        """Normaliza e armazena os coeficientes do filtro.

        Args:
            a0, a1, a2: Coeficientes do denominador (feedback).
            b0, b1, b2: Coeficientes do numerador (feedforward).
        """
        self.a0 = b0 / a0
        self.a1 = b1 / a0
        self.a2 = b2 / a0
        self.a3 = a1 / a0
        self.a4 = a2 / a0


def generate_sine(
    freq: float,
    n_samples: int,
    sample_rate: float = 200.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Generate a sine wave for testing.

    Args:
        freq: Sine frequency (Hz).
        n_samples: Number of samples to generate.
        sample_rate: Sampling rate (Hz), 200 by default.
        amplitude: Peak amplitude.
        phase: Initial phase (radians).

    Returns:
        1D float array with n_samples samples.
    """
    t = np.arange(n_samples) / sample_rate
    return amplitude * np.sin(2 * np.pi * freq * t + phase)


def plot_windowed_stats(
    data: np.ndarray,
    sample_rate: float,
    period: float = 1.6,
):
    """
    Split `data` into consecutive non-overlapping windows of `period` seconds
    and plot the mean, max, and min of each window against time.
    """
    period_samples = int(period * sample_rate)
    if period_samples <= 0:
        raise ValueError("period * sample_rate must be >= 1 sample")

    n_windows = len(data) // period_samples
    if n_windows == 0:
        raise ValueError(
            f"data too short: need at least {period_samples} samples for one window"
        )

    windows = data[: n_windows * period_samples].reshape(n_windows, period_samples)

    mean_ = windows.mean(axis=1)
    max_ = windows.max(axis=1)
    min_ = windows.min(axis=1)

    # Time axis: center of each window, in seconds
    t = (np.arange(n_windows) + 0.5) * period

    plt.plot(t, mean_, color="green", linewidth=2, label="mean")
    plt.plot(t, max_, color="tab:blue", linewidth=1, label="max")
    plt.plot(t, min_, color="tab:orange", linewidth=1, label="min")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def plot_cycle_max(
    signal: np.ndarray,
    sample_rate: float,
    period: float = 1.6,
    n_delay: int = 0,
):
    period_samples = int(period * sample_rate)
    if period_samples <= 0:
        raise ValueError("period * sample_rate must be >= 1 sample")

    n_cycles = len(signal) // period_samples
    if n_cycles == 0:
        raise ValueError(
            f"signal too short: need at least {period_samples} samples for one cycle"
        )

    cycle_max = (
        signal[: n_cycles * period_samples]
        .reshape(n_cycles, period_samples)
        .max(axis=0)
    )

    # Rotate (circular shift) by n_delay samples
    cycle_max = np.roll(cycle_max, n_delay)

    # Time axis in seconds, matching the units of set_xlim
    t = np.arange(period_samples) / sample_rate

    plt.plot(t, cycle_max, color="green", linewidth=2, label="cycle average")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def plot_cycle_average(
    signal: np.ndarray,
    sample_rate: float = 200.0,
    period: float = 1.6,
):
    period_samples = int(period * sample_rate)
    if period_samples <= 0:
        raise ValueError("period * sample_rate must be >= 1 sample")

    n_cycles = len(signal) // period_samples
    if n_cycles == 0:
        raise ValueError(
            f"signal too short: need at least {period_samples} samples for one cycle"
        )

    cycle_avg = (
        signal[: n_cycles * period_samples]
        .reshape(n_cycles, period_samples)
        .mean(axis=0)
    )

    n_delay = int(0.25 * sample_rate)
    cycle_avg = np.roll(cycle_avg, -n_delay)

    # Time axis in seconds, matching the units of set_xlim
    t = np.arange(period_samples) / sample_rate

    plt.plot(t, cycle_avg, color="green", linewidth=2, label="cycle average")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def plot_fft_spectrum(signal, fs=1.0, n_peaks=5):
    """
    Compute and plot the FFT spectrum of a signal, annotating the largest peaks.

    Parameters
    ----------
    signal : np.ndarray
        Input signal (1D array).
    fs : float
        Sampling frequency (Hz). Defaults to 1.0 (normalized frequency).
    n_peaks : int
        Number of largest peaks to annotate.

    Returns
    -------
    freqs : np.ndarray
        Frequency bins.
    magnitude : np.ndarray
        Magnitude spectrum (one-sided).
    peak_freqs : np.ndarray
        Frequencies of the top peaks.
    peak_mags : np.ndarray
        Magnitudes of the top peaks.
    """
    signal = np.asarray(signal).flatten()
    N = len(signal)

    # Compute FFT and one-sided spectrum
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    magnitude = np.abs(fft_vals) / N  # normalize
    magnitude[1:-1] *= 2  # account for two-sided -> one-sided energy

    # Find the top n_peaks local maxima
    peaks = []
    for i in range(1, len(magnitude) - 1):
        if magnitude[i] > magnitude[i - 1] and magnitude[i] > magnitude[i + 1]:
            peaks.append((magnitude[i], freqs[i]))
    peaks.sort(reverse=True)

    # Fall back to global top if not enough local maxima found
    if len(peaks) < n_peaks:
        idx = np.argsort(magnitude)[::-1][:n_peaks]
        peaks = [(magnitude[i], freqs[i]) for i in idx]
    else:
        peaks = peaks[:n_peaks]

    peak_mags = np.array([p[0] for p in peaks])
    peak_freqs = np.array([p[1] for p in peaks])

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(freqs, magnitude, color="steelblue", lw=1)
    plt.scatter(peak_freqs, peak_mags, color="red", zorder=5)

    for f, m in zip(peak_freqs, peak_mags):
        plt.annotate(
            f"{f:.2f} Hz\n({m:.3g})",
            xy=(f, m),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=9,
            color="darkred",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
        )

    plt.title(f"FFT Spectrum — top {n_peaks} peaks")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    return freqs, magnitude, peak_freqs, peak_mags


def report_data(path):
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        print(header)
        cell_data = []
        pos_data = []
        for i in range(400):
            next(reader)
        for row in reader:
            # print(type(row[0]), type(row[1]))
            cell_data.append(float(row[0]))
            pos_data.append(float(row[1]))
    cell_data = np.array(cell_data)
    pos_data = np.array(pos_data)

    print(len(cell_data), len(pos_data))
    # pos_data = generate_sine(1.8, len(pos_data))
    print("N seconds:", len(cell_data) / 200)
    print(np.mean(cell_data), np.mean(pos_data))

    plt.figure(figsize=(10, 5))

    x_values = np.linspace(0, 30, len(cell_data))

    f_pos = NEWFilter(200, 2, 1)
    f_cell = NEWFilter(200, 2, 1)

    w_start = 5
    w_end = w_start + 30

    # cell_data = cell_data[w_start * 200 : w_end * 200]
    # pos_data = pos_data[w_start * 200 : w_end * 200]
    # x_values = x_values[w_start * 200 : w_end * 200]

    unfiltered_cell = cell_data - np.mean(cell_data)
    cell_amp = np.max(cell_data) - np.min(cell_data)

    print("MAX FORCE:", cell_amp)
    # unfiltered_cell = unfiltered_cell / cell_amp
    filtered_cell = f_cell.process_block(unfiltered_cell)
    # plt.plot(x_values, y_values, label="CELL", color="red")

    unfiltered_pos = pos_data - np.mean(pos_data)
    pos_amp = np.max(pos_data) - np.min(pos_data)
    unfiltered_pos = unfiltered_pos / pos_amp
    filtered_pos = f_pos.process_block(unfiltered_pos)

    plot_windowed_stats(filtered_pos, 200)
    plot_windowed_stats(np.abs(filtered_cell), 200)

    plot_cycle_average(filtered_pos)
    plot_cycle_average(np.abs(filtered_cell))
    # plt.plot(x_values, unfiltered_pos, label="POS raw", color="green")
    # plt.plot(x_values, filtered_pos, label="POS filtered", color="red")
    # plt.plot(x_values, unfiltered_cell, label="CELL raw", color="blue")
    # plt.plot(x_values, filtered_cell, label="CELL filtered", color="orange")

    plt.title(f"Data vs time")
    plt.xlabel("LABEL")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # plot_fft_spectrum(filtered_pos, fs=200, n_peaks=5)
    # plot_fft_spectrum(cell_data, fs=200, n_peaks=5)


report_data(r"../dados_angelo/rec_sine.csv")
report_data(r"../dados_angelo/rec_b3.csv")
report_data(r"../dados_angelo/rec_b15.csv")
