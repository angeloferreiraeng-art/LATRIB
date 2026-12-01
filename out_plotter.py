import csv
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass
from scipy import signal


FILTER_CUTOFF = 10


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


def compare_fft(signals, labels=None, fs=200.0, n_peaks=5):
    """
    Compute and plot the FFT spectra of multiple signals on the same figure,
    annotating the largest peaks of each.

    Parameters
    ----------
    signals : list of np.ndarray
        List of input signals (each a 1D array).
    labels : list of str, optional
        Legend labels for each signal. Defaults to "Signal 0", "Signal 1", ...
    fs : float or list of float
        Sampling frequency (Hz). Either one value for all signals or a list
        with one entry per signal. Defaults to 1.0 (normalized frequency).
    n_peaks : int
        Number of largest peaks to annotate per signal.

    Returns
    -------
    results : list of dict
        One dict per signal with keys:
        ``freqs``, ``magnitude``, ``peak_freqs``, ``peak_mags``.
    """
    # --- Normalize inputs ------------------------------------------------
    if isinstance(signals, np.ndarray):
        signals = [signals]
    signals = [np.asarray(s).flatten() for s in signals]

    n_signals = len(signals)
    if labels is None:
        labels = [f"Signal {i}" for i in range(n_signals)]
    elif len(labels) != n_signals:
        raise ValueError("`labels` must have one entry per signal.")

    if np.isscalar(fs):
        fs_list = [float(fs)] * n_signals
    else:
        fs_list = list(fs)
        if len(fs_list) != n_signals:
            raise ValueError("`fs` must be a scalar or have one entry per signal.")

    # --- Compute spectra -------------------------------------------------
    results = []
    for sig, fs_i in zip(signals, fs_list):
        N = len(sig)
        fft_vals = np.fft.rfft(sig)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs_i)
        magnitude = np.abs(fft_vals) / N
        if len(magnitude) > 2:
            magnitude[1:-1] *= 2  # two-sided -> one-sided energy

        # Top n_peaks local maxima
        peaks = [
            (magnitude[i], freqs[i])
            for i in range(1, len(magnitude) - 1)
            if magnitude[i] > magnitude[i - 1] and magnitude[i] > magnitude[i + 1]
        ]
        peaks.sort(reverse=True)

        if len(peaks) < n_peaks:
            idx = np.argsort(magnitude)[::-1][:n_peaks]
            peaks = [(magnitude[i], freqs[i]) for i in idx]
        else:
            peaks = peaks[:n_peaks]

        peak_mags = np.array([p[0] for p in peaks])
        peak_freqs = np.array([p[1] for p in peaks])

        results.append(
            dict(
                freqs=freqs,
                magnitude=magnitude,
                peak_freqs=peak_freqs,
                peak_mags=peak_mags,
            )
        )

    # --- Plot ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.get_cmap("tab10")

    for i, (label, res) in enumerate(zip(labels, results)):
        color = cmap(i % 10)
        ax.plot(res["freqs"], res["magnitude"], color=color, lw=1, label=label)
        ax.scatter(
            res["peak_freqs"],
            res["peak_mags"],
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
            s=40,
        )

        for f, m in zip(res["peak_freqs"], res["peak_mags"]):
            ax.annotate(
                f"{f:.2f} Hz\n({m:.3g})",
                xy=(f, m),
                xytext=(5, 8),
                textcoords="offset points",
                fontsize=8,
                color=color,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
            )

    ax.set_title(f"FFT Spectrum — top {n_peaks} peaks per signal")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    plt.show()

    return results


def mk_derivative(data):
    der = np.zeros(len(data))
    for i in range(1, len(data) - 1):
        der[i] = data[i + 1] - data[i - 1]
    return der


def get_data(path):
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        print(header)
        cell_data = []
        pos_data = []
        for i in range(400):
            next(reader)
        last_values = [0, 0]
        for row in reader:
            # print(type(row[0]), type(row[1]))
            if row[0] == "NULL":
                row[0] = last_values[0]
            else:
                last_values[0] = float(row[0])
            if row[1] == "NULL":
                row[1] = last_values[1]
            else:
                last_values[1] = float(row[1])
            cell_data.append(float(row[0]))
            pos_data.append(float(row[1]))
    cell_data = np.array(cell_data)
    pos_data = np.array(pos_data)
    return cell_data, pos_data


def compare_window(d_list, x0, x1, sample_rate=200, period=1.6):
    sample_period = int(sample_rate * period)
    colors = ["red", "green", "blue"]
    plt.figure(figsize=(10, 5))

    w_size = (x1 - x0) * sample_period
    s0 = x0 * sample_period
    s1 = x1 * sample_period
    for data, color in zip(d_list, colors):
        print("MEAN VALUE:", np.mean(data))
        filter = NEWFilter(200, FILTER_CUTOFF, 1)
        filtered = filter.process_block(data)
        amp = np.max(data) - np.min(data)
        filtered = filtered - np.nanmean(filtered)
        period_samples = int(period * sample_rate)
        window = filtered[s0:s1]
        t = np.arange(s1 - s0) / sample_rate
        plt.plot(t, window, color=color, linewidth=2, label="cycle average")

    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def compare_data(d_list):
    colors = ["red", "green", "blue"]
    plt.figure(figsize=(10, 5))
    period = 1.6
    sample_rate = 200

    for data, color in zip(d_list, colors):
        print("MEAN VALUE:", np.mean(data))
        filter = NEWFilter(200, FILTER_CUTOFF, 1)
        filtered = data  # filter.process_block(data)
        amp = np.max(data) - np.min(data)
        filtered = filtered - np.nanmean(filtered)
        period_samples = int(period * sample_rate)
        n_cycles = len(filtered) // period_samples
        cycle_avg = np.nanmean(
            filtered[: n_cycles * period_samples].reshape(n_cycles, period_samples),
            axis=0,
        )

        n_delay = int(0.25 * sample_rate)
        cycle_avg = np.roll(cycle_avg, -n_delay)

        t = np.arange(period_samples) / sample_rate

        plt.plot(t, cycle_avg, color=color, linewidth=2, label="cycle average")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


positions = []

c1, p1 = get_data(r"../dados_angelo/sine_1kg.csv")
c2, p2 = get_data(r"../dados_angelo/epak_b3_1kg.csv")
c3, p3 = get_data(r"../dados_angelo/peak_b15_1kg.csv")

v1 = mk_derivative(p1)
v2 = mk_derivative(p2)
v3 = mk_derivative(p3)

compare_data([p1, p2, p3])
compare_fft([p1, p2, p3])
compare_fft([c1, c2, c3])

compare_window([c1, p1, v1], 50, 60)
compare_window([c2, p2, v2], 50, 60)
compare_window([c3, p3, v3], 50, 60)

compare_window([c1, c2, c3], 50, 60)
