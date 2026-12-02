"""Cliente UDP para o datalogger DLG (DLG0221 / DLG4K), porta 41401.

Fluxo: configurar canais -> AcqSetup -> AcqStart -> ler pacotes AcqData -> AcqStop.
Todas as structs são little-endian e sem padding (#pragma pack(1)).
"""

from __future__ import annotations

import socket
import struct
import time
import threading  # ALTERACAO ENCODER 5: receber a 200 Hz sem depender do desenho Tk.
from collections import deque  # ALTERACAO ENCODER 5: fila entre aquisicao e interface.
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ALTERACAO ENCODER 1: importacao local; a pasta do colega e autocontida.
from encoder_reader_new import (
    EncoderReader,
    ENCODER_INDEX,
    DLG_CHANNELS,
    DEFAULT_CALIBRATION,
)

# --------------------------------------------------------------------------
# Protocolo
# --------------------------------------------------------------------------
OP_ACQSETUP: int = 0x1000
OP_ACQSETUP_R: int = 0x1001
OP_ACQSTART: int = 0x1002
OP_ACQSTART_R: int = 0x1003
OP_ACQSTOP: int = 0x1006
OP_ACQSTOP_R: int = 0x1007
OP_ACQDATA: int = 0x100B
OP_SETCHCFG: int = 0x2002
OP_SETCHCFG_R: int = 0x2003

_HDR: struct.Struct = struct.Struct("<HH")  # PacketCode, Reserved
_RESP: struct.Struct = struct.Struct("<HHH")  # PacketCode, Reserved, Error
_ACQ_SETUP: struct.Struct = struct.Struct("<HHfHHHHhh8h")
_ACQ_SETUP_R: struct.Struct = struct.Struct("<HHHf")  # + Error, SampleFreq real
_SET_CH: struct.Struct = struct.Struct("<HHH6hHHH")
_DATA_HDR: struct.Struct = struct.Struct("<HHiifhhiii")  # até Samples[] (32 bytes)

DATA_HEADER_SIZE: int = _DATA_HDR.size
DATA_MAX_SAMPLES: int = 720
RECV_BUFFER: int = 2048  # maior que 32 + 2*720 = 1472

N_MAX_CHAN: int = 8
N_CHANNELS: int = 8


def _i16(v: int) -> int:
    """Converte um inteiro para o intervalo assinado de 16 bits (-32768..32767).

    Args:
        v: Valor inteiro a ser convertido.

    Returns:
        O valor reinterpretado como inteiro de 16 bits com sinal.
    """
    return ((int(v) + 0x8000) & 0xFFFF) - 0x8000


def _u16(v: int) -> int:
    """Converte um inteiro para o intervalo não assinado de 16 bits (0..65535).

    Args:
        v: Valor inteiro a ser convertido.

    Returns:
        O valor mascarado para 16 bits sem sinal.
    """
    return int(v) & 0xFFFF


def parse_pack(
    bytes: bytes, n_channels: int
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """Interpreta um datagrama AcqData e retorna os valores por canal.

    Cada pacote contém um cabeçalho seguido de ``n_bursts`` amostras para cada
    um dos ``n_channels`` canais, intercaladas (burst-major). A função
    transpoõe os dados para que cada linha corresponda a um canal.

    Args:
        bytes: Datagrama UDP cru recebido do datalogger.
        n_channels: Número de canais presentes no pacote.

    Returns:
        Array NumPy de forma ``(n_channels, n_bursts)`` com as amostras
        inteiras convertidas para ``float64``. Se o pacote for inválido ou
        vazio, retorna ``(n_channels, 0)``. ALTERACAO ENCODER 6: ausencia
        de amostra nao pode virar uma posicao falsa de zero grau.
    """
    if (
        len(bytes) < DATA_HEADER_SIZE
        or struct.unpack_from("<H", bytes)[0] != OP_ACQDATA
    ):
        # ALTERACAO ENCODER 6: ACK/truncamento nao representa posicao zero.
        return np.empty((n_channels, 0), dtype=float)
    h = _DATA_HDR.unpack_from(bytes)
    frame_no: int = h[2]
    ts: int = h[3]
    freq: float = h[4]
    n_bursts: int = h[5]
    n_sig: int = h[6]
    # ALTERACAO ENCODER 6: exigir todos os bursts evita transformar um pacote
    # truncado em uma leitura aparentemente valida ou misturar os canais.
    if (
        n_sig != n_channels
        or n_bursts <= 0
        or n_bursts * n_sig > DATA_MAX_SAMPLES
        or len(bytes) < DATA_HEADER_SIZE + 2 * n_bursts * n_sig
        or not np.isfinite(freq)
        or freq <= 0
    ):
        return np.empty((n_channels, 0), dtype=float)
    stride: int = n_channels
    avail: int = (len(bytes) - DATA_HEADER_SIZE) // 2
    bursts: int = avail // stride
    if n_bursts > 0:
        bursts = min(bursts, n_bursts)
    if bursts <= 0:
        return np.empty((n_channels, 0), dtype=float)
    flat: list[int] = list(
        struct.unpack_from("<%dh" % (bursts * stride), bytes, DATA_HEADER_SIZE)
    )
    data: list[list[int]] = [flat[b * stride : (b + 1) * stride] for b in range(bursts)]
    transposed: list[list[int]] = [list(row) for row in zip(*data)]
    assert len(transposed) == n_channels, (
        "ERROR: Transposed parsed frame has wrong size"
    )
    return np.array(transposed)


# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------
@dataclass
class ChannelConfig:
    """Configuração de um único canal de aquisição.

    Attributes:
        gain: Ganho aplicado na conversão de engenharia.
        offset: Offset aplicado na conversão de engenharia.
        cutoff_freq: Frequência de corte do filtro BiQuad (Hz).
        resonance: Ressonância (Q) do filtro BiQuad.
        t_sensor: Tipo de sensor (0=tensão, 1=corrente, 2=ponte completa,
            3=1/4 ponte, 4=1/2 ponte, 5=ICP, ...).
        i_lpf: Índice do filtro passa-baixa interno do hardware.
        i_gain_idx: Índice em ``GAIN_VALUES`` (5 -> 300).
        i_sens_pwr: Índice da tensão de excitação do sensor.
        input_dc: 1 para acoplamento DC (100K), 0 para flutuante.
        input_ac: 1 para acoplamento AC.
        use_balance: 1 para habilitar o balanceamento.
        balance: Valor de balanceamento.
    """

    gain: float = 1.0
    offset: float = 0.0
    cutoff_freq: float = 0.1
    resonance: float = 0.7071
    t_sensor: int = (
        4  # 0 tensão, 1 corrente, 2 ponte completa, 3 1/4, 4 1/2 ponte, 5 ICP...
    )
    i_lpf: int = 0
    i_gain_idx: int = 5  # índice em GAIN_VALUES (5 -> 300)
    i_sens_pwr: int = 2  # índice da tensão de excitação
    input_dc: int = 0  # 1: 100K, 0: flutuante
    input_ac: int = 0
    use_balance: int = 0
    balance: int = 0

    @classmethod
    def strain_gauge(cls) -> ChannelConfig:
        """Retorna uma configuração típica para extensômetro (1/2 ponte).

        Returns:
            Uma instância de ``ChannelConfig`` pré-preenchida para uso com
            extensômetros.
        """
        return cls(
            gain=1.0,
            offset=0.0,
            cutoff_freq=0.1,
            resonance=0.7071,
            t_sensor=(
                4  # 0 tensão, 1 corrente, 2 ponte completa, 3 1/4, 4 1/2 ponte, 5 ICP...
            ),
            i_lpf=0,
            i_gain_idx=5,  # índice em GAIN_VALUES (5 -> 300)
            i_sens_pwr=2,  # índice da tensão de excitação
            input_dc=0,  # 1: 100K, 0: flutuante
            input_ac=0,
            use_balance=0,
            balance=0,
        )

    @classmethod
    def encoder(cls) -> ChannelConfig:
        """Retorna uma configuração típica para encoder (sensor de corrente).

        Returns:
            Uma instância de ``ChannelConfig`` pré-preenchida para uso com
            encoders.
        """
        return cls(
            gain=1.0,
            offset=0.0,
            cutoff_freq=0.1,
            resonance=0.7071,
            t_sensor=(
                1  # 0 tensão, 1 corrente, 2 ponte completa, 3 1/4, 4 1/2 ponte, 5 ICP...
            ),
            i_lpf=0,
            # ALTERACAO ENCODER 2: mesmo preset corrente/x3/LPF0 do JSON.
            i_gain_idx=1,
            i_sens_pwr=1,
            input_dc=1,
            input_ac=0,
            use_balance=0,
            balance=0,
        )


@dataclass
class SensorsConfig:
    """Configuração completa da conexão e dos canais do datalogger.

    Attributes:
        ip_address: Endereço IP do datalogger.
        port: Porta UDP do datalogger.
        bind_ip: IP local para bind (``""`` = 0.0.0.0).
        bind_port: Porta local para bind.
        rate_hz: Frequência de amostragem desejada (Hz).
        n_bursts_pack: Amostras por canal em cada pacote.
        timeout_s: Timeout de leitura/confirmação (s).
        channel_configs: Lista com a configuração de cada canal.
    """

    ip_address: str = "192.168.1.100"
    port: int = 41401
    bind_ip: str = ""  # "" = 0.0.0.0
    bind_port: int = 41402
    rate_hz: float = 200.0
    n_bursts_pack: int = 1  # amostras por canal em cada pacote
    timeout_s: float = 1.0  # timeout de leitura / confirmação
    channel_configs: list[ChannelConfig] = field(
        default_factory=lambda: [
            ChannelConfig(),
            ChannelConfig.strain_gauge(),
            ChannelConfig(),
            ChannelConfig.encoder(),
            ChannelConfig(),
            ChannelConfig(),
            ChannelConfig(),
            ChannelConfig(),
        ]
    )

    # ALTERACAO ENCODER 1: somente o caminho do fit e o limite angular sao
    # novos. O valor e do disco, ja com margem; nao e o RPM do motor.
    encoder_calibration_path: str = str(DEFAULT_CALIBRATION)
    encoder_max_speed_deg_s: float = 460.0

    @classmethod
    def from_config(cls, src: dict[str, str]) -> SensorsConfig:
        """Constrói uma ``SensorsConfig`` a partir de um dicionário de strings.

        O dicionário deve conter chaves no formato
        ``SENSORS_CHANNEL{i}_{PARAM}`` para cada canal, além das chaves
        globais ``SENSORS_IP``, ``SENSORS_PORT``, etc.

        Args:
            src: Dicionário de configuração (valores como strings).

        Returns:
            Uma instância de ``SensorsConfig`` preenchida com os valores
            convertidos.
        """
        ch_confs: list[ChannelConfig] = []
        for i in range(N_CHANNELS):
            conf = ChannelConfig(
                gain=float(src[f"SENSORS_CHANNEL{i}_GAIN"]),
                offset=float(src[f"SENSORS_CHANNEL{i}_OFFSET"]),
                cutoff_freq=float(src[f"SENSORS_CHANNEL{i}_CUTOFF"]),
                resonance=float(src[f"SENSORS_CHANNEL{i}_RESONANCE"]),
                t_sensor=int(src[f"SENSORS_CHANNEL{i}_TYPE"]),
                i_lpf=int(src[f"SENSORS_CHANNEL{i}_LPF"]),
                i_gain_idx=int(src[f"SENSORS_CHANNEL{i}_GAIN_IDX"]),
                i_sens_pwr=int(src[f"SENSORS_CHANNEL{i}_SENS_PWR"]),
                input_dc=int(src[f"SENSORS_CHANNEL{i}_INPUT_DC"]),
                input_ac=int(src[f"SENSORS_CHANNEL{i}_INPUT_AC"]),
                use_balance=int(src[f"SENSORS_CHANNEL{i}_USE_BALANCE"]),
                balance=int(src[f"SENSORS_CHANNEL{i}_BALANCE"]),
            )
            ch_confs.append(conf)
        return cls(
            src["SENSORS_IP"],
            int(src["SENSORS_PORT"]),
            src["SENSORS_BIND_IP"],
            int(src["SENSORS_BIND_PORT"]),
            float(src["SENSORS_RATE"]),
            int(src["SENSORS_FRAME_PER_PACKET"]),
            float(src["SENSORS_TIMEOUT"]),
            ch_confs,
            encoder_calibration_path=src.get(
                "ENCODER_CALIBRATION_PATH", str(DEFAULT_CALIBRATION)
            ),
            encoder_max_speed_deg_s=float(src.get("ENCODER_MAX_SPEED_DEG_S", "460")),
        )


@dataclass
class Converter:
    """Conversão linear de engenharia: ``y = x * gain + offset``.

    Attributes:
        offset: Offset da reta de conversão.
        gain: Ganho da reta de conversão.
    """

    def __init__(self, offset: float, gain: float) -> None:
        """Inicializa o conversor.

        Args:
            offset: Offset da reta de conversão.
            gain: Ganho da reta de conversão.
        """
        self.offset: float = offset
        self.gain: float = gain

    def process(self, value: float) -> float:
        """Aplica a conversão a um único valor.

        Args:
            value: Valor bruto de entrada.

        Returns:
            O valor convertido ``value * gain + offset``.
        """
        return value * self.gain + self.offset

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return block * self.gain + self.offset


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


class Sensors:
    """Wrapper da conexão UDP com o DLG.

    Gerencia a configuração dos canais, o setup da aquisição, a leitura de
    pacotes e o pós-processamento (filtragem e conversão de engenharia).

    Attributes:
        address: Tupla ``(ip, port)`` do datalogger.
        rate_hz: Frequência de amostragem efetiva (Hz).
        samples_per_pack: Amostras por canal em cada pacote.
        timeout: Timeout de socket (s).
        bind_point: Tupla ``(ip, port)`` local de bind.
        channel_configs: Configuração dos canais.
        sock: Socket UDP.
        filters: Filtros BiQuad por canal.
        converters: Conversores lineares por canal.
        types: Tipo de sensor por canal.
    """

    def __init__(self, config: SensorsConfig) -> None:
        """Inicializa a conexão, configura os canais e faz o AcqSetup.

        Args:
            config: Configuração completa da conexão e dos canais.

        Raises:
            OSError: Se o bind da porta local falhar.
            RuntimeError: Se o envio UDP for incompleto ou a configuração de
                algum canal for truncada.
        """
        print(f"Connecting to Datalogger at IP {config.ip_address} PORT {config.port}")
        self.address: tuple[str, int] = (config.ip_address, config.port)
        self.rate_hz: float = config.rate_hz
        self.samples_per_pack: int = config.n_bursts_pack
        self.timeout: float = config.timeout_s
        self.bind_point: tuple[str, int] = (config.bind_ip, config.bind_port)
        self.channel_configs: list[ChannelConfig] = config.channel_configs
        # ALTERACAO ENCODER 2: validar a calibracao antes de abrir conexoes e
        # usar exatamente o preset com o qual o fit angular foi aprovado.
        self.encoder = EncoderReader(
            config.encoder_calibration_path, config.encoder_max_speed_deg_s
        )
        self.encoder.apply_preset(self.channel_configs[ENCODER_INDEX])
        # ALTERACAO ENCODER 5: uma unica thread recebe e trata cada amostra;
        # os metodos publicos apenas consomem (raw, convertido) da mesma fila.
        self._samples = deque()
        self._samples_ready = threading.Condition()
        self._reader_stop = threading.Event()
        self._reader_thread = None
        self._reader_error = None
        self._last_frame = None
        self._last_sample_ns = None
        self.rejected_packets = 0
        sock: socket.socket = socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP
        )
        try:
            sock.bind((config.bind_ip or "0.0.0.0", config.bind_port))
        except OSError:
            sock.close()
            raise
        sock.settimeout(self.timeout)
        self.sock: socket.socket = sock

        payload: bytes = _HDR.pack(OP_ACQSTOP, 0)
        sent: int = self.sock.sendto(payload, self.address)
        if sent != len(payload):
            raise RuntimeError("envio UDP incompleto")
        # self.flush()
        self.filters: list[BiQuadFilter] = []
        self.converters: list[Converter] = []
        self.types: list[int] = []
        for i, cfg in enumerate(config.channel_configs):
            # print(i,cfg)
            # cfg = config.channel_configs[i]
            payload = _SET_CH.pack(
                OP_SETCHCFG,
                0,
                0,
                # ALTERACAO ENCODER 7: DLG usa canais fisicos 1..8.
                _i16(DLG_CHANNELS[i]),
                _i16(cfg.t_sensor),
                _i16(cfg.i_gain_idx),
                _i16(cfg.i_lpf),
                _i16(cfg.i_sens_pwr),
                _i16(cfg.balance),
                _u16(cfg.input_dc),
                _u16(cfg.input_ac),
                _u16(cfg.use_balance),
            )
            sent = self.sock.sendto(payload, self.address)
            assert sent == len(payload), (
                f"Failed to configure DataLogger CH-{i}, Config was truncated."
            )
            self.types.append(cfg.t_sensor)
            print("CHANNEL CFG:", cfg.cutoff_freq, cfg.offset, cfg.gain)
            filter: BiQuadFilter = BiQuadFilter(
                self.rate_hz, cfg.cutoff_freq, cfg.resonance
            )
            # filter.set_unfiltered()
            self.filters.append(filter)
            converter: Converter = Converter(cfg.offset, cfg.gain)

            self.converters.append(converter)
        # ALTERACAO ENCODER 8: SETCHCFG_R nao pode ser confundido com a taxa
        # do SETUP. A versao faseada tambem verifica rejeicoes de configuracao.
        self.rate_hz = self.acq_setup_new(self.rate_hz, self.samples_per_pack)
        self.sock.settimeout(min(self.timeout, 0.05))

    # ALTERACAO ENCODER 5: os auxiliares abaixo pertencem somente a aquisicao.
    # Eles nao interferem no gerador senoidal ou na comunicacao Modbus.
    def close(self):
        """Encerra thread e socket para permitir uma nova captura sem disputa."""
        if not hasattr(self, "sock") or self.sock.fileno() < 0:
            return
        self.stop()
        self.sock.close()

    def _publish(self, raw, converted):
        """Entrega uma amostra completa; overflow explicito evita perda silenciosa."""
        with self._samples_ready:
            if len(self._samples) >= 8192:
                raise RuntimeError(
                    "Fila DLG cheia: leitura da interface/arquivo nao acompanhou a aquisicao"
                )
            self._samples.append((raw, converted))
            self._samples_ready.notify_all()

    def _convert_sample(self, raw, qpc_ns):
        """CH3 usa o nucleo angular; demais canais conservam filtro e conversor."""
        converted = np.full(N_CHANNELS, np.nan)
        for idx in range(N_CHANNELS):
            if idx == ENCODER_INDEX:
                # ALTERACAO ENCODER 4: nem BiQuad nem media sobre um sinal
                # modular. O nucleo aceita wraps e rejeita saltos impossiveis.
                converted[idx] = self.encoder.process(float(raw[idx]), qpc_ns)
            elif np.isfinite(raw[idx]):
                converted[idx] = self.converters[idx].process(
                    self.filters[idx].process(float(raw[idx]))
                )
        return converted

    def _publish_missing(self, now_ns):
        """Marca uma perda real e atualiza a idade da ultima ancora valida."""
        raw = np.full(N_CHANNELS, np.nan)
        self._publish(raw, self._convert_sample(raw, now_ns))

    def _receive_loop(self):
        """Recebe todos os bursts e trata o encoder antes da entrega para a GUI.

        O tempo e estimado por taxa/frame a partir da recepcao. Isso preserva
        intervalos de 5 ms quando o Windows entrega varios pacotes juntos.
        A fase avanca no maximo 500 ppm e nenhuma amostra e datada no futuro.
        """
        try:
            while not self._reader_stop.is_set():
                try:
                    packet, address = self.sock.recvfrom(RECV_BUFFER)
                    received_ns = time.perf_counter_ns()
                except socket.timeout:
                    self._publish_missing(time.perf_counter_ns())
                    continue
                # ALTERACAO ENCODER 6: nao aceitar dados de outro emissor ou
                # interpretar ACK de START/STOP como uma amostra de zero grau.
                if address != self.address:
                    continue
                if (
                    len(packet) >= _HDR.size
                    and struct.unpack_from("<H", packet)[0] != OP_ACQDATA
                ):
                    continue
                blocks = parse_pack(packet, N_CHANNELS)
                if blocks.shape[1] == 0:
                    self.rejected_packets += 1
                    self._publish_missing(received_ns)
                    continue
                header = _DATA_HDR.unpack_from(packet)
                frame = header[2] & 0xFFFFFFFF
                frame_delta = (
                    1
                    if self._last_frame is None
                    else (frame - self._last_frame) & 0xFFFFFFFF
                )
                if frame_delta == 0 or frame_delta >= 0x80000000:
                    # Duplicata/atrasado nao pode confirmar novamente a posicao.
                    self.rejected_packets += 1
                    self._publish_missing(received_ns)
                    continue
                if abs(header[4] - self.rate_hz) > max(0.01, self.rate_hz * 0.001):
                    raise RuntimeError(
                        "Taxa ACQDATA diverge do SETUP; tempo angular invalido"
                    )
                period_ns = round(1_000_000_000 / self.rate_hz)
                bursts = blocks.shape[1]
                end_ns = received_ns
                if self._last_sample_ns is not None:
                    interval_ns = frame_delta * bursts * period_ns
                    predicted_ns = self._last_sample_ns + interval_ns
                    phase_ns = min(
                        max(0, received_ns - predicted_ns),
                        max(1, round(interval_ns * 0.0005)),
                    )
                    end_ns = min(received_ns, predicted_ns + phase_ns)
                # Apos uma ausencia publicada, nao reutilizar tempos anteriores
                # a ela. Bursts realmente antigos seguem rejeitados pelo nucleo.
                if self.encoder.last_output is not None:
                    minimum_end = (
                        self.encoder.state.last_input_qpc + (bursts - 1) * period_ns + 1
                    )
                    end_ns = min(received_ns, max(end_ns, minimum_end))
                for burst_idx in range(bursts):
                    qpc_ns = end_ns - (bursts - 1 - burst_idx) * period_ns
                    raw = blocks[:, burst_idx].astype(float)
                    self._publish(raw, self._convert_sample(raw, qpc_ns))
                self._last_frame = frame
                self._last_sample_ns = end_ns
        except Exception as exc:
            self._reader_error = exc
            self._reader_stop.set()
            with self._samples_ready:
                self._samples_ready.notify_all()

    def _take_one(self):
        """Espera somente uma amostra; sem dados devolve lacuna, nunca zero."""
        deadline = time.monotonic() + self.timeout
        with self._samples_ready:
            while not self._samples and not self._reader_stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._samples_ready.wait(remaining)
            if self._reader_error is not None:
                raise RuntimeError("Aquisicao DLG interrompida") from self._reader_error
            if self._samples:
                return self._samples.popleft()
        return np.full(N_CHANNELS, np.nan), np.full(N_CHANNELS, np.nan)

    def _take_many(self, limit=None):
        """Consome apenas o que ja chegou, mantendo o desenho da GUI responsivo."""
        with self._samples_ready:
            if self._reader_error is not None:
                raise RuntimeError("Aquisicao DLG interrompida") from self._reader_error
            count = (
                len(self._samples) if limit is None else min(len(self._samples), limit)
            )
            return [self._samples.popleft() for _ in range(count)]

    def __exit__(self, *exc) -> None:
        """ALTERACAO ENCODER 5: fecha tambem a thread que usa o socket."""
        self.close()

    def __del__(self) -> None:
        """ALTERACAO ENCODER 5: tolera construcao parcial ou socket ja fechado."""
        try:
            self.close()
        except Exception:
            pass

    def acq_setup_new(self, rate_hz: float, n_bursts: int = 1) -> float:
        """Configura a aquisição aguardando a resposta correta do aparelho.

        Descarta respostas espúrias (ex.: ``SETCHCFG_R`` ou ``ACQDATA``
        remanescentes) até receber um ``ACQSETUP_R``.

        Args:
            rate_hz: Frequência de amostragem desejada (Hz).
            n_bursts: Amostras por canal em cada pacote.

        Returns:
            A frequência real informada pelo aparelho (Hz).

        Raises:
            TimeoutError: Se nenhuma resposta chegar dentro do timeout.
            RuntimeError: Se o aparelho reportar erro em SetChConfig ou
                AcqSetup.
            AssertionError: Se a resposta AcqSetup estiver truncada.
        """
        icm: list[int] = [0] * N_MAX_CHAN
        for i in range(N_CHANNELS):
            icm[i] = _i16(
                DLG_CHANNELS[i]
            )  # ALTERACAO ENCODER 7: mesma ordem do SETCHCFG.
        payload: bytes = _ACQ_SETUP.pack(
            OP_ACQSETUP,
            0,
            float(rate_hz),
            0,
            0,
            0,
            0,
            _i16(n_bursts),
            _i16(N_CHANNELS),
            *icm,
        )
        sent: int = self.sock.sendto(payload, self.address)
        assert sent == len(payload), (
            "Failed to send full setup payload to datalogger connection."
        )
        # Reads until the ACQSETUP_R shows up, skipping stray replies
        # (e.g. SETCHCFG_R from the channel configs) and leftover ACQDATA.
        deadline: float = time.time() + self.timeout
        while True:
            if time.time() > deadline:
                pass
                raise TimeoutError("sem resposta ao AcqSetup")
            try:
                resp: bytes
                resp, _ = self.sock.recvfrom(RECV_BUFFER)
            except socket.timeout:
                raise TimeoutError("sem resposta ao AcqSetup") from None
            except ConnectionResetError:  # Windows: ICMP "port unreachable"
                continue
            if len(resp) < _HDR.size:
                continue
            code: int = struct.unpack_from("<H", resp)[0]
            if code == OP_SETCHCFG_R and len(resp) >= _RESP.size:
                err: int = _RESP.unpack_from(resp)[2]
                if err != 0:
                    raise RuntimeError(f"SetChConfig falhou (erro {err})")
                    # pass
                continue
            if code != OP_ACQSETUP_R:
                continue
            # ALTERACAO ENCODER 8: firmwares antigos podem responder apenas
            # com codigo/reservado/erro; nesse caso conserva-se a taxa pedida.
            if len(resp) < _RESP.size:
                raise RuntimeError("resposta AcqSetup truncada")
            _, _, err = _RESP.unpack_from(resp)
            real = (
                _ACQ_SETUP_R.unpack_from(resp)[3]
                if len(resp) >= _ACQ_SETUP_R.size
                else rate_hz
            )
            if err != 0:
                raise RuntimeError(f"AcqSetup falhou (erro {err})")
            if not np.isfinite(real) or real <= 0:
                raise RuntimeError("AcqSetup retornou taxa invalida")
            if abs(real - rate_hz) > 1e-6 * max(rate_hz, 1.0):
                print(f"frequência pedida {rate_hz:.3f} Hz, real {real:.3f} Hz")
            return real

    def acq_setup(self, rate_hz: float, n_bursts: int = 1) -> float:
        """Configura a aquisição. Retorna a frequência real informada pelo aparelho.

        Versão simplificada que lê uma única resposta.

        Args:
            rate_hz: Frequência de amostragem desejada (Hz).
            n_bursts: Amostras por canal em cada pacote.

        Returns:
            A frequência real informada pelo aparelho (Hz), ou ``rate_hz``
            caso a resposta seja inválida.
        """
        icm: list[int] = [0] * N_CHANNELS
        for i in range(N_CHANNELS):
            icm[i] = _i16(
                DLG_CHANNELS[i]
            )  # ALTERACAO ENCODER 7: compatibilidade da API antiga.
        payload: bytes = _ACQ_SETUP.pack(
            OP_ACQSETUP,
            0,
            float(rate_hz),
            0,
            0,
            0,
            0,
            _i16(n_bursts),
            _i16(N_CHANNELS),
            *icm,
        )
        self.sock.sendto(payload, self.address)
        resp: bytes
        resp, _ = self.sock.recvfrom(RECV_BUFFER)
        if resp is not None and len(resp) >= _ACQ_SETUP_R.size:
            real: float = _ACQ_SETUP_R.unpack_from(resp)[3]
            if abs(real - rate_hz) > 1e-6 * max(rate_hz, 1.0):
                print("frequência pedida %.3f Hz, real %.3f Hz", rate_hz, real)
            return real
        return float(rate_hz)

    def calibrate_filter(
        self,
        idx: int,
        n_samples: int = 256,
        min_freq: float = 2.0,
        max_cutoff: float = 100,
    ) -> None:
        """Estima a frequência de corte ideal para um canal a partir do ruído.

        Coleta amostras, calcula o espectro e escolhe um cutoff baseado no
        primeiro pico significativo acima de ``min_freq``. Ao final, o filtro
        do canal é substituído por um com cutoff fixo de 15 Hz e ressonância 1.

        Args:
            idx: Índice do canal a calibrar.
            n_samples: Número de amostras a coletar.
            min_freq: Frequência mínima (Hz) para ignorar deriva DC.
            max_cutoff: Cutoff máximo permitido (Hz).
        """
        self.flush()

        # ALTERACAO ENCODER 10: filtro linear sobre raw modular distorce wrap;
        # o CH3 ja recebe o tratamento angular aprovado, sem este autoajuste.
        if idx == ENCODER_INDEX:
            raise ValueError("CH3 usa calibracao angular do JSON; nao aplicar BiQuad")
        # Collect n_samples frames, each containing n_channel values
        samples: np.ndarray = np.array(
            [self.read_raw() for _ in range(n_samples)], dtype=float
        )
        signal_data: np.ndarray = samples[:, idx]

        # Detrend, window, and compute one-sided FFT magnitude
        detrended: np.ndarray = signal_data - np.mean(signal_data)
        windowed: np.ndarray = detrended * np.hanning(len(detrended))
        fft_vals: np.ndarray = np.abs(np.fft.rfft(windowed))
        freqs: np.ndarray = np.fft.rfftfreq(len(detrended), d=1.0 / self.rate_hz)

        # Focus on frequencies above min_freq to ignore near-DC drift
        mask: np.ndarray = freqs >= min_freq
        valid_freqs: np.ndarray = freqs[mask]
        valid_mags: np.ndarray = fft_vals[mask]

        lowest_noise_freq: float | None = None
        if len(valid_mags) >= 3:
            median_mag: float = np.median(valid_mags)
            mad: float = np.median(np.abs(valid_mags - median_mag))
            threshold: float = max(median_mag + 3.0 * mad, 0.15 * np.max(valid_mags))

            peaks: np.ndarray = (
                np.where(
                    (valid_mags[1:-1] > valid_mags[:-2])
                    & (valid_mags[1:-1] >= valid_mags[2:])
                    & (valid_mags[1:-1] >= threshold)
                )[0]
                + 1
            )

            if len(peaks) > 0:
                lowest_noise_freq = valid_freqs[peaks[0]]
            else:
                lowest_noise_freq = valid_freqs[np.argmax(valid_mags)]

        raw_cutoff: float = (
            lowest_noise_freq * 0.8
            if lowest_noise_freq is not None
            else self.rate_hz / 10.0
        )

        # Clamp to safe BiQuad range and caller's max_cutoff
        upper_bound: float = min(max_cutoff, 0.498 * self.rate_hz)
        new_cutoff: float = float(np.clip(raw_cutoff, 0.5, upper_bound))

        print(
            f"Channel {idx}: lowest noise peak at {lowest_noise_freq} Hz -> "
            f"cutoff set to {new_cutoff:.2f} Hz"
        )
        self.filters[idx] = BiQuadFilter(self.rate_hz, new_cutoff, 1.0)

    def start(self) -> None:
        """ALTERACAO ENCODER 5: inicia uma captura independente da GUI.

        Uma unica thread recebe todos os bursts, evitando backlog enquanto o Tk
        desenha. As leituras publicas consomem amostras ja tratadas dessa fila.
        """
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self.flush()
        self.sock.settimeout(min(self.timeout, 0.05))
        with self._samples_ready:
            self._samples.clear()
        self.encoder.reset()
        self._last_frame = None
        self._last_sample_ns = None
        self._reader_error = None
        self.rejected_packets = 0
        self._reader_stop.clear()
        self.sock.sendto(_HDR.pack(OP_ACQSTART, 0), self.address)
        self._reader_thread = threading.Thread(
            target=self._receive_loop, name="dlg-encoder-reader", daemon=True
        )
        self._reader_thread.start()

    def stop(self) -> None:
        """ALTERACAO ENCODER 5: para a recepcao antes de liberar o socket."""
        self._reader_stop.set()
        try:
            self.sock.sendto(_HDR.pack(OP_ACQSTOP, 0), self.address)
        finally:
            if self._reader_thread is not None:
                self._reader_thread.join(timeout=0.5)
            with self._samples_ready:
                self._samples_ready.notify_all()

    def set_filter(self, idx: int, cutoff: float) -> None:
        """Substitui o filtro de um canal por um novo com o cutoff dado.

        Args:
            idx: Índice do canal.
            cutoff: Nova frequência de corte (Hz).

        Raises:
            AssertionError: Se ``idx`` estiver fora dos limites.
        """
        assert idx <= N_CHANNELS, "SETTING FILTER OUT OF BOUNDS"
        # ALTERACAO ENCODER 10: impedir que a UI reintroduza o filtro antigo.
        if idx == ENCODER_INDEX:
            raise ValueError("CH3 usa tratamento angular; filtro BiQuad nao se aplica")
        new_filter: BiQuadFilter = BiQuadFilter(self.rate_hz, cutoff, 1.0)
        self.filters[idx] = new_filter

    def set_converter(self, idx: int, gain: float, offset: float) -> None:
        """Substitui o conversor de um canal.

        Args:
            idx: Índice do canal.
            gain: Novo ganho.
            offset: Novo offset.

        Raises:
            AssertionError: Se ``idx`` estiver fora dos limites.
        """
        assert idx <= N_CHANNELS, "SETTING CONVERTER OUT OF BOUNDS"
        # ALTERACAO ENCODER 10: a calibracao aprovada e a unica conversao do CH3.
        if idx == ENCODER_INDEX:
            raise ValueError("CH3 usa slope/intercept do encoder_external_ch3.json")
        print(f"adjusting channel {idx} curve to {gain}*x+{offset}")
        new_converter: Converter = Converter(offset, gain)
        self.converters[idx] = new_converter

    def read(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: uma unica conversao; read_nice ja devolve graus."""
        return self.read_nice()

    def read_nice(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: amostra tratada mais recente, sem media de raw.

        Na passagem por zero, a media de dois raw distantes pode produzir uma
        posicao inexistente no meio da volta. Uma leitura pontual tambem nao
        deve acumular atraso se o chamador consulta mais devagar que 200 Hz.
        Para arquivar todas as amostras, use read_many em vez desta rota.
        """
        rows = self._take_many()
        return rows[-1][1] if rows else self._take_one()[1]

    def read_raw(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: bruto da proxima amostra, com perdas em NaN."""
        return self.read_unchecked()

    def read_unchecked(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: preserva cada burst, sem calcular sua media."""
        return self._take_one()[0]

    def read_many_unchecked(self, drain_timeout: float = 0.0) -> np.ndarray:
        """ALTERACAO ENCODER 9: somente a thread toca recvfrom; aqui lemos a fila.

        drain_timeout permanece na assinatura para chamadas antigas. A leitura
        em lote e imediata para nao travar a interface esperando 32 pacotes.
        """
        return self.read_many_raw()

    def read_many_raw(self, n_samples: int = 32, log_errors=True) -> np.ndarray:
        """ALTERACAO ENCODER 9: ate n_samples amostras reais disponiveis."""
        rows = self._take_many(n_samples)
        return (
            np.vstack([row[0] for row in rows]) if rows else np.empty((0, N_CHANNELS))
        )

    def read_many_raw2(
        self, drain_timeout: float = 0.0, max_errors: int = 100000
    ) -> np.ndarray:
        """ALTERACAO ENCODER 9: alias sem espera infinita quando faltam dados."""
        return self.read_many_raw()

    def read_many_32(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: nome antigo, agora sem segunda filtragem do CH3."""
        return self.read_many()

    def read_many(self) -> np.ndarray:
        """ALTERACAO ENCODER 9: lote disponivel ja calibrado; CH3 em graus.

        A fila recebe a 200 Hz mesmo quando a GUI desenha mais devagar. Seu
        tamanho real define o array: perdas nao podem virar linhas inventadas.
        """
        rows = self._take_many()
        return (
            np.vstack([row[1] for row in rows]) if rows else np.empty((0, N_CHANNELS))
        )

    def read_buffered(self, b_size: int = 16) -> np.ndarray:
        """ALTERACAO ENCODER 9: media bruta apenas para calibrar os outros canais.

        O CH3 conserva o ultimo raw do bloco para nunca fazer media sobre wrap.
        A calibracao angular aprovada e carregada pelo adaptador, separadamente.
        """
        raw = np.vstack([self.read_raw() for _ in range(b_size)])
        result = np.mean(raw, axis=0)
        result[ENCODER_INDEX] = raw[-1, ENCODER_INDEX]
        return result

    def flush(self) -> None:
        """ALTERACAO ENCODER 5: nao disputar recvfrom com a thread de aquisicao.

        Durante captura, limpa somente a fila de entrega. O historico causal
        continua recebendo dados, sem abrir buracos ao desenhar ou trocar tela.
        """
        if self._reader_thread is not None and self._reader_thread.is_alive():
            with self._samples_ready:
                self._samples.clear()
            return
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recvfrom(RECV_BUFFER)
        except (BlockingIOError, ConnectionResetError):
            pass
        finally:
            self.sock.settimeout(self.timeout)

    def register_configs(self, dst: dict[str, str]) -> None:
        """Grava a configuração atual no dicionário de destino.

        Valores que podem mudar em runtime vêm dos objetos vivos
        (conversores e filtros); valores estáticos vêm de
        ``channel_configs``.

        Args:
            dst: Dicionário de configuração a ser atualizado in-place.
        """
        # ALTERACAO ENCODER 1: persistir o caminho e o limite de forma legivel.
        dst["ENCODER_CALIBRATION_PATH"] = str(self.encoder.calibration_path)
        dst["ENCODER_MAX_SPEED_DEG_S"] = str(self.encoder.max_speed_deg_s)
        for i in range(N_CHANNELS):
            cfg: ChannelConfig = self.channel_configs[i]
            # values that can change at runtime come from the live objects
            dst[f"SENSORS_CHANNEL{i}_GAIN"] = str(self.converters[i].gain)
            dst[f"SENSORS_CHANNEL{i}_OFFSET"] = str(self.converters[i].offset)
            dst[f"SENSORS_CHANNEL{i}_CUTOFF"] = str(self.filters[i].cutoff)
            dst[f"SENSORS_CHANNEL{i}_RESONANCE"] = str(self.filters[i].resonance)
            dst[f"SENSORS_CHANNEL{i}_TYPE"] = str(self.types[i])
            # static values come from the stored config
            dst[f"SENSORS_CHANNEL{i}_LPF"] = str(cfg.i_lpf)
            dst[f"SENSORS_CHANNEL{i}_GAIN_IDX"] = str(cfg.i_gain_idx)
            dst[f"SENSORS_CHANNEL{i}_SENS_PWR"] = str(cfg.i_sens_pwr)
            dst[f"SENSORS_CHANNEL{i}_INPUT_DC"] = str(cfg.input_dc)
            dst[f"SENSORS_CHANNEL{i}_INPUT_AC"] = str(cfg.input_ac)
            dst[f"SENSORS_CHANNEL{i}_USE_BALANCE"] = str(cfg.use_balance)
            dst[f"SENSORS_CHANNEL{i}_BALANCE"] = str(cfg.balance)

        dst["SENSORS_IP"] = str(self.address[0])
        dst["SENSORS_PORT"] = str(self.address[1])
        dst["SENSORS_BIND_IP"] = str(self.bind_point[0])
        dst["SENSORS_BIND_PORT"] = str(self.bind_point[1])
        dst["SENSORS_RATE"] = str(self.rate_hz)
        dst["SENSORS_FRAME_PER_PACKET"] = str(self.samples_per_pack)
        dst["SENSORS_TIMEOUT"] = str(self.timeout)
