# ALTERACAO ENCODER A: arquivo novo, copiado do modulo isolado.
# As anotacoes explicam classes e etapas; a matematica original foi preservada.
"""Tratamento isolado do sinal CH3, usando apenas a biblioteca padrao.

Fontes: EncoderCore/src/encoder_state.c e o filtro angular de
Supervisorio/orchestrator_runtime.py. Nao acessa DLG, Drive, rede, UI ou disco.

Uso com o JSON de calibracao fornecido pelo chamador (json.load):
    calibration = EncoderCalibration.from_dict(payload)
    config = EncoderConfig.reciprocating(
        radius_mm=5.0, max_physical_speed_mm_s=40.0)
    encoder = EncoderState(config, qpc_frequency=1_000_000,
                           calibration=calibration)
    result = encoder.update_raw(0, -9900)
    result = encoder.update_raw(5000, -9890)  # 200 Hz
    result = encoder.update_raw(10000, None)  # perda real

QPC e inteiro, com a frequencia real informada na construcao. O limite de
velocidade ja deve incluir a margem fisica do ensaio. O perfil reciprocante
usa fator 1; o padrao preserva o fator 5 do nucleo C para os demais modos.
Saturacao e quarentena de entrada sao sinalizadas por InputFlags.

EncoderState e causal, sem suavizacao temporal do angulo. Em rejeicoes, os
campos de posicao conservam a ultima ancora: consulte accepted/sample_status
antes de usa-los como medida nova. path_distance_mm soma modulos e pode
acumular ruido; nao e o progresso monotono de termino do ensaio.

filter_external_encoder_angles e o pos-processamento separado de PosEncExt:
reconstroi transicoes entre ancoras e devolve a mascara de quarentena. Essa
interpolacao usa uma ancora posterior e nao pertence ao controle causal.
"""

from dataclasses import dataclass, replace
from enum import IntEnum, IntFlag
import math
from typing import Mapping, Sequence


class SampleStatus(IntEnum):
    """ALTERACAO ENCODER A: Explica por que a amostra passou ou foi rejeitada; evita tratar falha como zero grau."""
    ACCEPTED = 0
    MISSING = 1
    QUARANTINE = 2
    SATURATED = 3
    NON_MONOTONIC_TIME = 4
    IMPOSSIBLE_JUMP = 5
    INVALID_CALIBRATION = 6


class Health(IntEnum):
    """ALTERACAO ENCODER A: Distingue medida recente, sinal antigo e falha; qualidade pertence a leitura, nao ao motor."""
    WAITING = 0
    OK = 1
    DEGRADED = 2
    STALE_STOP = 3
    FAILED = 4


class Direction(IntEnum):
    """ALTERACAO ENCODER A: Representa o sinal do movimento sem depender da posicao ou RPM do Drive."""
    REVERSE = -1
    UNKNOWN = 0
    FORWARD = 1


class InputFlags(IntFlag):
    """ALTERACAO ENCODER A: Permite que a aquisicao informe ausencia, saturacao ou quarentena antes do calculo."""
    HAS_VALUE = 1
    QUARANTINE = 2
    SATURATED = 4


@dataclass(frozen=True)
class EncoderCalibration:
    """ALTERACAO ENCODER A: Guarda o fit e o preset angular aprovados; imutavel para nao mudar durante a captura."""
    slope: float
    intercept: float
    schema_version: int = 1
    channel: int = 3
    sensor_type: int = 1
    gain_index: int = 1
    lpf_index: int = 0
    quality_accepted: bool = True
    modulus_deg: float = 360.0
    purpose: str = "encoder_ch3_angle_deg"
    unit: str = "deg"

    def __post_init__(self):
        """ALTERACAO ENCODER A: Rejeita fit, unidade ou preset incompativel antes de converter o raw."""
        if self.schema_version != 1 or self.channel != 3:
            raise ValueError("Calibracao exige schema 1 e CH3")
        if (self.sensor_type, self.gain_index, self.lpf_index) != (1, 1, 0):
            raise ValueError("Preset deve ser corrente/x3/LPF0")
        if not self.quality_accepted or self.purpose != "encoder_ch3_angle_deg":
            raise ValueError("Calibracao angular ausente ou reprovada")
        if self.unit.lower() not in ("deg", "degree", "degrees", "grau", "graus"):
            raise ValueError("Unidade deve ser graus")
        if (not math.isfinite(self.slope) or abs(self.slope) < 1e-15
                or not math.isfinite(self.intercept)):
            raise ValueError("Fit linear invalido")
        if not math.isfinite(self.modulus_deg) or abs(self.modulus_deg - 360.0) > 1e-9:
            raise ValueError("Modulo deve ser 360 graus")

    @classmethod
    def from_dict(cls, payload: Mapping) -> "EncoderCalibration":
        # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
        """Converte o JSON angular atual, sem ler ou modificar arquivos."""
        fit = payload["fit"]
        channel = payload["channel"]
        if channel == "CH3":
            channel = 3
        quality = payload["quality"]
        if quality.get("adc_saturation_samples", 0) != 0:
            raise ValueError("Calibracao contem saturacao do ADC")
        return cls(
            slope=float(fit["slope"]), intercept=float(fit["intercept"]),
            schema_version=payload["schema_version"], channel=channel,
            sensor_type=payload["tSensor"], gain_index=payload["iGain"],
            lpf_index=payload["iLPF"], quality_accepted=quality["accepted"] is True,
            modulus_deg=float(fit["normalize_modulo_deg"]),
            purpose=payload["purpose"], unit=payload["unit"],
        )


@dataclass(frozen=True)
class EncoderConfig:
    """ALTERACAO ENCODER A: Reune as tolerancias fisicas e temporais, evitando numeros escondidos no filtro."""
    radius_mm: float = 10.0
    max_physical_speed_mm_s: float = 100.0
    innovation_factor: float = 5.0
    innovation_margin_deg: float = 2.0
    innovation_min_gate_deg: float = 3.0
    velocity_window_s: float = 0.10
    movement_deadband_mm: float = 0.001
    direction_confirm_mm: float = 0.02
    direction_confirm_samples: int = 2
    stationary_confirm_s: float = 0.25
    stale_stop_s: float = 0.10
    failure_timeout_s: float = 3.0

    def __post_init__(self):
        """ALTERACAO ENCODER A: Impede limites invalidos que tornariam o gate permissivo ou o tempo incoerente."""
        positive = (self.radius_mm, self.max_physical_speed_mm_s,
                    self.innovation_factor, self.innovation_min_gate_deg,
                    self.velocity_window_s, self.stale_stop_s)
        nonnegative = (self.innovation_margin_deg, self.movement_deadband_mm,
                       self.direction_confirm_mm, self.stationary_confirm_s)
        if any(not math.isfinite(v) or v <= 0.0 for v in positive):
            raise ValueError("Raio, velocidade, janela e limites devem ser positivos")
        if any(not math.isfinite(v) or v < 0.0 for v in nonnegative):
            raise ValueError("Margens e distancias devem ser nao negativas")
        if (not isinstance(self.direction_confirm_samples, int)
                or self.direction_confirm_samples < 1):
            raise ValueError("direction_confirm_samples deve ser inteiro positivo")
        if (not math.isfinite(self.failure_timeout_s)
                or self.failure_timeout_s <= self.stale_stop_s):
            raise ValueError("failure_timeout_s deve exceder stale_stop_s")

    @classmethod
    def reciprocating(cls, **overrides) -> "EncoderConfig":
        # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
        """Perfil RECIP_PHYSICAL_V1, com a margem de velocidade ja incluida."""
        return replace(cls(innovation_factor=1.0), **overrides)


@dataclass
class EncoderOutput:
    """ALTERACAO ENCODER A: Retrato de uma chamada: accepted informa se a posicao e nova ou apenas a ancora conservada."""
    sample_status: SampleStatus = SampleStatus.MISSING
    health: Health = Health.WAITING
    accepted: bool = False
    initialized: bool = False
    accepted_age_s: float = 0.0
    angle_deg: float = 0.0
    unwrapped_deg: float = 0.0
    relative_deg: float = 0.0
    relative_mm: float = 0.0
    signed_increment_mm: float = 0.0
    absolute_increment_mm: float = 0.0
    path_distance_mm: float = 0.0
    signed_turns: float = 0.0
    path_turns: float = 0.0
    speed_mm_s: float = 0.0
    disk_rpm: float = 0.0
    direction: Direction = Direction.UNKNOWN
    stationary: bool = False
    stationary_duration_s: float = 0.0
    reversal_confirmed: bool = False
    extreme_relative_mm: float = 0.0
    extreme_qpc: int = 0
    accepted_gap_s: float = 0.0  # maior gap entre amostras aceitas, como no C


@dataclass
class EncoderQuality:
    """ALTERACAO ENCODER A: Conta perdas e rejeicoes para avaliar a leitura sem esconder os pontos ruins."""
    input_samples: int = 0
    accepted_samples: int = 0
    missing_samples: int = 0
    quarantine_samples: int = 0
    saturated_samples: int = 0
    non_monotonic_samples: int = 0
    impossible_jump_samples: int = 0
    reversals: int = 0
    max_accepted_gap_s: float = 0.0


def normalize_angle(angle_deg: float) -> float:
    # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
    """Normaliza em [0, 360), preservando a regra fmod do C."""
    result = math.fmod(angle_deg, 360.0)
    return result + 360.0 if result < 0.0 else result


def wrapped_delta(current_deg: float, previous_deg: float) -> float:
    # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
    """Menor deslocamento angular, preservando o sinal nos limites +/-180."""
    delta = current_deg - previous_deg
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return delta


class EncoderState:
    # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
    """Estado causal por amostra; update_angle recebe graus ja calibrados.

    update_raw aplica raw*slope+intercept antes da mesma cadeia. Sinalize
    InputFlags.SATURATED quando a aquisicao detectar saturacao. None/NaN/Inf
    representam perda; flags=0 tambem marca ausencia de medida.
    """

    def __init__(self, config: EncoderConfig | None = None,
                 qpc_frequency: int = 1_000_000,
                 calibration: EncoderCalibration | None = None):
        """ALTERACAO ENCODER A: Cria um estado por captura e fixa a escala temporal QPC para calcular dt corretamente."""
        if not isinstance(qpc_frequency, int) or qpc_frequency <= 0:
            raise ValueError("qpc_frequency deve ser inteiro positivo")
        self.config = config if config is not None else EncoderConfig()
        self.calibration = calibration
        self.qpc_frequency = qpc_frequency
        self.mm_per_degree = (2.0 * math.pi * self.config.radius_mm) / 360.0
        self.reset()

    def reset(self) -> None:
        # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
        """Reinicia a sessao e seus contadores; preserva configuracao e fit."""
        self.has_input = False
        self.has_accepted = False
        self.first_input_qpc = 0
        self.last_input_qpc = 0
        self.last_accepted_qpc = 0
        self.last_motion_qpc = 0
        self.last_angle_deg = 0.0
        self.last_unwrapped_deg = 0.0
        self.origin_unwrapped_deg = 0.0
        self.path_distance_mm = 0.0
        self.speed_mm_s = 0.0
        self.direction = Direction.UNKNOWN
        self._reset_candidate()
        self.current_extreme_unwrapped_deg = 0.0
        self.current_extreme_qpc = 0
        self._velocity: list[tuple[int, float]] = []
        self._quality = EncoderQuality()

    def get_quality(self) -> EncoderQuality:
        """ALTERACAO ENCODER A: Devolve uma copia para o chamador consultar contadores sem alterar o filtro."""
        return replace(self._quality)

    def _seconds_between(self, later: int, earlier: int) -> float:
        """ALTERACAO ENCODER A: Converte diferencas inteiras de QPC em segundos sem perder precisao subtraindo floats grandes."""
        return (later - earlier) / self.qpc_frequency

    def _health_at(self, qpc: int) -> tuple[Health, float]:
        """ALTERACAO ENCODER A: Usa a idade da ultima ancora aceita; amostra rejeitada nao renova a validade da posicao."""
        if not self.has_accepted:
            age = self._seconds_between(qpc, self.first_input_qpc) if self.has_input else 0.0
        else:
            age = max(0.0, self._seconds_between(qpc, self.last_accepted_qpc))
        if age >= self.config.failure_timeout_s:
            return Health.FAILED, age
        if age >= self.config.stale_stop_s:
            return Health.STALE_STOP, age
        if not self.has_accepted:
            return Health.WAITING, age
        return (Health.DEGRADED if age > 0.0 else Health.OK), age

    def _output(self, qpc: int, status: SampleStatus) -> EncoderOutput:
        """ALTERACAO ENCODER A: Monta uma saida independente; em perdas conserva a ancora mas sinaliza que ela nao e medida nova."""
        health, age = self._health_at(qpc)
        circumference = 2.0 * math.pi * self.config.radius_mm
        output = EncoderOutput(
            sample_status=status, health=health, initialized=self.has_accepted,
            accepted_age_s=age, direction=self.direction,
            path_distance_mm=self.path_distance_mm, speed_mm_s=self.speed_mm_s,
            disk_rpm=self.speed_mm_s * 60.0 / circumference,
            accepted_gap_s=self._quality.max_accepted_gap_s,
        )
        if self.has_accepted:
            output.angle_deg = self.last_angle_deg
            output.unwrapped_deg = self.last_unwrapped_deg
            output.relative_deg = self.last_unwrapped_deg - self.origin_unwrapped_deg
            output.relative_mm = output.relative_deg * self.mm_per_degree
            output.signed_turns = output.relative_deg / 360.0
            output.path_turns = self.path_distance_mm / circumference
            output.stationary_duration_s = max(
                0.0, self._seconds_between(qpc, self.last_motion_qpc))
            output.stationary = output.stationary_duration_s >= self.config.stationary_confirm_s
        return output

    def _velocity_push(self, qpc: int) -> None:
        """ALTERACAO ENCODER A: Ajusta uma reta no historico causal limitado para obter velocidade sem diferenciar ruido amostra a amostra."""
        self._velocity = [
            (t, a) for t, a in self._velocity
            if self._seconds_between(qpc, t) <= self.config.velocity_window_s
        ][-255:]
        self._velocity.append((qpc, self.last_unwrapped_deg))
        count = len(self._velocity)
        self.speed_mm_s = 0.0
        if count < 2:
            return
        sum_t = sum_a = sum_tt = sum_ta = 0.0
        first_qpc = self._velocity[0][0]
        for sample_qpc, angle in self._velocity:
            t = self._seconds_between(sample_qpc, first_qpc)
            sum_t += t
            sum_a += angle
            sum_tt += t * t
            sum_ta += t * angle
        denominator = count * sum_tt - sum_t * sum_t
        if abs(denominator) >= 1e-18:
            self.speed_mm_s = ((count * sum_ta - sum_t * sum_a) / denominator) * self.mm_per_degree

    def _reset_candidate(self) -> None:
        """ALTERACAO ENCODER A: Limpa uma tentativa de sentido para nao somar movimentos opostos como confirmacao."""
        self.candidate_direction = Direction.UNKNOWN
        self.candidate_samples = 0
        self.candidate_distance_mm = 0.0

    def _update_direction(self, qpc: int, increment_mm: float, output: EncoderOutput) -> None:
        """ALTERACAO ENCODER A: Exige distancia e amostras no mesmo sentido antes de confirmar reversao e o extremo observado."""
        if abs(increment_mm) < self.config.movement_deadband_mm:
            return
        sign = Direction.FORWARD if increment_mm > 0.0 else Direction.REVERSE
        if ((self.direction == Direction.FORWARD
             and self.last_unwrapped_deg > self.current_extreme_unwrapped_deg)
                or (self.direction == Direction.REVERSE
                    and self.last_unwrapped_deg < self.current_extreme_unwrapped_deg)):
            self.current_extreme_unwrapped_deg = self.last_unwrapped_deg
            self.current_extreme_qpc = qpc
        if self.direction != Direction.UNKNOWN and sign == self.direction:
            self._reset_candidate()
            return
        if self.candidate_direction != sign:
            self.candidate_direction = sign
            self.candidate_samples = 1
            self.candidate_distance_mm = abs(increment_mm)
        else:
            self.candidate_samples += 1
            self.candidate_distance_mm += abs(increment_mm)
        if (self.candidate_samples < self.config.direction_confirm_samples
                or self.candidate_distance_mm < self.config.direction_confirm_mm):
            return
        if self.direction != Direction.UNKNOWN:
            output.reversal_confirmed = True
            output.extreme_relative_mm = (
                self.current_extreme_unwrapped_deg - self.origin_unwrapped_deg) * self.mm_per_degree
            output.extreme_qpc = self.current_extreme_qpc
            self._quality.reversals += 1
        self.direction = sign
        self.current_extreme_unwrapped_deg = self.last_unwrapped_deg
        self.current_extreme_qpc = qpc
        self._reset_candidate()

    def update_angle(self, qpc: int, angle_deg: float | None,
                     flags: InputFlags = InputFlags.HAS_VALUE) -> EncoderOutput:
        """ALTERACAO ENCODER A: Valida tempo e flags, corrige wrap e aplica o gate antes de mover a ancora ou acumular distancia."""
        self._quality.input_samples += 1
        if not self.has_input:
            self.has_input = True
            self.first_input_qpc = qpc
        elif qpc <= self.last_input_qpc:
            self._quality.non_monotonic_samples += 1
            return self._output(qpc, SampleStatus.NON_MONOTONIC_TIME)
        self.last_input_qpc = qpc
        if not flags & InputFlags.HAS_VALUE or angle_deg is None or not math.isfinite(angle_deg):
            self._quality.missing_samples += 1
            return self._output(qpc, SampleStatus.MISSING)
        if flags & InputFlags.SATURATED:
            self._quality.saturated_samples += 1
            return self._output(qpc, SampleStatus.SATURATED)
        if flags & InputFlags.QUARANTINE:
            self._quality.quarantine_samples += 1
            return self._output(qpc, SampleStatus.QUARANTINE)

        normalized = normalize_angle(angle_deg)
        increment_mm = 0.0
        if self.has_accepted:
            dt = self._seconds_between(qpc, self.last_accepted_qpc)
            delta = wrapped_delta(normalized, self.last_angle_deg)
            gate = (self.config.max_physical_speed_mm_s / self.mm_per_degree
                    * dt * self.config.innovation_factor + self.config.innovation_margin_deg)
            gate = min(179.5, max(self.config.innovation_min_gate_deg, gate))
            if abs(delta) > gate:
                self._quality.impossible_jump_samples += 1
                return self._output(qpc, SampleStatus.IMPOSSIBLE_JUMP)
            self._quality.max_accepted_gap_s = max(self._quality.max_accepted_gap_s, dt)
            self.last_unwrapped_deg += delta
            increment_mm = delta * self.mm_per_degree
            if abs(increment_mm) < self.config.movement_deadband_mm:
                increment_mm = 0.0
            self.path_distance_mm += abs(increment_mm)
            self.last_angle_deg = normalized
            self.last_accepted_qpc = qpc
            if increment_mm != 0.0:
                self.last_motion_qpc = qpc
        else:
            self.has_accepted = True
            self.last_angle_deg = normalized
            self.last_unwrapped_deg = normalized
            self.origin_unwrapped_deg = normalized
            self.last_accepted_qpc = qpc
            self.last_motion_qpc = qpc
            self.current_extreme_unwrapped_deg = normalized
            self.current_extreme_qpc = qpc

        self._quality.accepted_samples += 1
        self._velocity_push(qpc)
        output = self._output(qpc, SampleStatus.ACCEPTED)
        output.accepted = True
        output.health = Health.OK
        output.accepted_age_s = 0.0
        output.signed_increment_mm = increment_mm
        output.absolute_increment_mm = abs(increment_mm)
        self._update_direction(qpc, increment_mm, output)
        output.direction = self.direction
        return output

    def update_raw(self, qpc: int, raw_value: int | None,
                   flags: InputFlags = InputFlags.HAS_VALUE) -> EncoderOutput:
        """ALTERACAO ENCODER A: Aplica o fit uma unica vez e encaminha a mesma cadeia de validacao angular."""
        if self.calibration is None:
            self._quality.input_samples += 1
            return EncoderOutput(sample_status=SampleStatus.INVALID_CALIBRATION,
                                 health=Health.FAILED)
        angle = (None if raw_value is None else
                 raw_value * self.calibration.slope + self.calibration.intercept)
        return self.update_angle(qpc, angle, flags)


def interpolate_crossing_qpc(qpc0: int, position0: float, qpc1: int,
                             position1: float, boundary: float) -> int | None:
    # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
    """Interpola uma fronteira entre duas medidas aceitas; None sem cruzamento."""
    if qpc1 <= qpc0 or position1 == position0:
        return None
    if boundary < min(position0, position1) or boundary > max(position0, position1):
        return None
    fraction = (boundary - position0) / (position1 - position0)
    if not 0.0 <= fraction <= 1.0:
        return None
    return math.floor(float(qpc0) + fraction * (qpc1 - qpc0) + 0.5)


def _nearest_unwrapped_angle(angle_deg: float, reference_deg: float) -> float:
    """ALTERACAO ENCODER A: Escolhe a volta mais proxima da previsao para comparar angulos sem uma falsa descontinuidade em zero."""
    return angle_deg + 360.0 * round((reference_deg - angle_deg) / 360.0)


def _median(values: Sequence[float]) -> float:
    """ALTERACAO ENCODER A: Estima um incremento tipico com resistencia a valores extremos no pos-processamento."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def filter_external_encoder_angles(
    raw_angles: Sequence[float | None], nominal_step_deg: float,
    sample_rate_hz: float = 50.0,
) -> tuple[list[float | None], list[int]]:
    # ALTERACAO ENCODER A: copia local do algoritmo validado; regras preservadas.
    """Filtro offline original: predicao, histerese e reconstrucao de quarentena.

    A entrada ja esta em graus calibrados, com posicoes None para perdas.
    nominal_step_deg e o maior passo angular esperado por amostra:
    max_speed_mm_s * 180 / (pi * radius_mm * sample_rate_hz).
    Informe 200 Hz para o pipeline principal. O padrao legado de 50 Hz e os
    tempos de confirmacao/historico (0.100/0.300 s) preservam o filtro atual.
    Saida: angulos em [0,360) e mascara (1=reconstruido/quarentena).
    None/NaN/Inf continuam lacunas e nunca viram medidas interpoladas.
    """
    output: list[float | None] = [None] * len(raw_angles)
    quarantine = [0] * len(raw_angles)
    nominal_step = max(0.0, float(nominal_step_deg))
    rate_hz = max(1.0, float(sample_rate_hz))
    confirm_samples = max(2, int(round(0.100 * rate_hz)))
    history_samples = max(2, int(round(0.300 * rate_hz)))
    local_gate = max(3.0, nominal_step * 3.0 + 0.75)
    last_angle: float | None = None
    last_idx: int | None = None
    velocity = 0.0
    velocity_history: list[float] = []
    in_quarantine = False
    buffered: list[tuple[int, float]] = []
    stable_chain: list[tuple[int, float]] = []

    def remember_step(step: float) -> None:
        """ALTERACAO ENCODER A: Guarda so o historico recente de incrementos para prever o angulo seguinte."""
        nonlocal velocity, velocity_history
        velocity_history.append(step)
        velocity_history = velocity_history[-history_samples:]
        velocity = _median(velocity_history)

    def close_quarantine(endpoint_idx: int, endpoint_angle: float) -> None:
        """ALTERACAO ENCODER A: Reconstroi entre ancoras confiaveis e marca a interpolacao para nao confundi-la com medida aceita."""
        nonlocal last_angle, last_idx, buffered, stable_chain, in_quarantine
        if last_angle is None or last_idx is None:
            return
        span = max(1, endpoint_idx - last_idx)
        for sample_idx, _raw in buffered:
            fraction = (sample_idx - last_idx) / span
            output[sample_idx] = last_angle + (endpoint_angle - last_angle) * fraction
            quarantine[sample_idx] = 1
        remember_step((endpoint_angle - last_angle) / span)
        last_angle, last_idx = endpoint_angle, endpoint_idx
        buffered, stable_chain = [], []
        in_quarantine = False

    for idx, raw_angle in enumerate(raw_angles):
        if raw_angle is None or not math.isfinite(raw_angle):
            if in_quarantine:
                quarantine[idx] = 1
            continue
        normalized = raw_angle % 360.0
        if last_angle is None or last_idx is None:
            output[idx] = normalized
            last_angle, last_idx = normalized, idx
            continue
        elapsed = max(1, idx - last_idx)
        prediction = last_angle + velocity * elapsed
        if not in_quarantine:
            candidate = _nearest_unwrapped_angle(normalized, prediction)
            innovation_gate = max(local_gate, abs(velocity) * 3.0 + 0.75)
            if abs(candidate - prediction) <= innovation_gate:
                output[idx] = candidate
                remember_step((candidate - last_angle) / elapsed)
                last_angle, last_idx = candidate, idx
                continue
            in_quarantine = True
            buffered = [(idx, normalized)]
            stable_chain = [(idx, candidate)]
            quarantine[idx] = 1
            continue

        buffered.append((idx, normalized))
        quarantine[idx] = 1
        previous_reference = stable_chain[-1][1] if stable_chain else prediction
        candidate = _nearest_unwrapped_angle(normalized, previous_reference)
        if abs(candidate - previous_reference) <= local_gate:
            stable_chain.append((idx, candidate))
        else:
            stable_chain = [(idx, _nearest_unwrapped_angle(normalized, prediction))]
        if len(stable_chain) >= confirm_samples:
            endpoint_idx, endpoint_angle = stable_chain[-1]
            elapsed = max(1, endpoint_idx - last_idx)
            prediction = last_angle + velocity * elapsed
            recovery_gate = max(
                8.0, local_gate + elapsed * max(abs(velocity), nominal_step) * 1.5)
            if abs(endpoint_angle - prediction) <= recovery_gate:
                close_quarantine(endpoint_idx, endpoint_angle)

    if in_quarantine and last_angle is not None and last_idx is not None:
        for sample_idx, _raw in buffered:
            output[sample_idx] = last_angle + velocity * (sample_idx - last_idx)
            quarantine[sample_idx] = 1
    return [None if a is None else a % 360.0 for a in output], quarantine
