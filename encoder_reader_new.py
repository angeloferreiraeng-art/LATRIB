"""ALTERACAO ENCODER 1: adaptador simples entre o CH3 e o nucleo validado.

O programa do colega continua lendo um vetor de oito canais. Esta classe
cuida apenas do CH3: carrega o fit, aplica o preset correspondente e devolve
graus. Ela nao muda a curva senoidal nem envia comandos ao motor.
"""

import json
import math
from pathlib import Path

from encoder_signal import EncoderCalibration, EncoderConfig, EncoderState, InputFlags


# ALTERACAO ENCODER 1: mantemos a convencao existente do colega (indice 3
# identifica CH3). O indice 0, antes enviado como canal invalido, representa
# agora CH8; assim os oito canais fisicos 1..8 aparecem uma unica vez.
ENCODER_INDEX = 3
DLG_CHANNELS = (8, 1, 2, 3, 4, 5, 6, 7)
DEFAULT_CALIBRATION = Path(__file__).with_name("encoder_external_ch3.json")


class EncoderReader:
    """ALTERACAO ENCODER 1: concentra as regras do encoder em um unico lugar.

    O gate recebe um limite angular do disco, em graus/s, ja com margem.
    Usamos raio unitario internamente para converter esse limite para a API
    do nucleo: v = omega * raio. O angulo independe desse raio auxiliar;
    grandezas em mm do nucleo nao sao usadas por este adaptador.
    """

    def __init__(self, calibration_path=DEFAULT_CALIBRATION, max_speed_deg_s=460.0):
        # ALTERACAO ENCODER 1: caminho relativo e resolvido junto ao programa,
        # permitindo copiar a pasta inteira sem depender do diretorio do terminal.
        path = Path(calibration_path)
        if not path.is_absolute():
            path = Path(__file__).parent / path
        self.calibration_path = path.resolve()
        self.payload = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        self.calibration = EncoderCalibration.from_dict(self.payload)
        self.max_speed_deg_s = float(max_speed_deg_s)
        if not math.isfinite(self.max_speed_deg_s) or self.max_speed_deg_s <= 0:
            raise ValueError("ENCODER_MAX_SPEED_DEG_S deve ser positivo e finito")
        config = EncoderConfig.reciprocating(
            radius_mm=1.0,
            max_physical_speed_mm_s=math.radians(self.max_speed_deg_s),
        )
        # perf_counter_ns fornece ticks em ns; por isso a frequencia e 10**9.
        self.state = EncoderState(config, qpc_frequency=1_000_000_000,
                                  calibration=self.calibration)
        self.last_output = None

    def apply_preset(self, channel_config):
        """ALTERACAO ENCODER 2: fit e preset precisam descrever o mesmo sinal.

        Copiamos os campos do JSON antes de configurar o DLG. A curva antiga
        do config.txt usava ganho x1 e nao pode converter o raw adquirido em x3.
        """
        required = {"tSensor": 1, "iGain": 1, "iLPF": 0, "iSensPwr": 1,
                    "fInputDCImp": 1, "fInputACImp": 0, "use_balance": False}
        if any(self.payload.get(key) != value for key, value in required.items()):
            raise ValueError("Calibracao exige corrente/x3/LPF0/2.5V/DC/sem balanco")
        for attr, key in (("t_sensor", "tSensor"), ("i_gain_idx", "iGain"),
                          ("i_lpf", "iLPF"), ("i_sens_pwr", "iSensPwr"),
                          ("input_dc", "fInputDCImp"), ("input_ac", "fInputACImp")):
            setattr(channel_config, attr, int(self.payload[key]))
        channel_config.use_balance = 0
        channel_config.balance = 0
        channel_config.gain = self.calibration.slope
        channel_config.offset = self.calibration.intercept

    def reset(self):
        """ALTERACAO ENCODER 3: cada captura comeca com origem e historico novos."""
        self.state.reset()
        self.last_output = None

    def process(self, raw, qpc_ns):
        """ALTERACAO ENCODER 4: converte uma amostra, nunca uma media de raw.

        Rejeicoes viram NaN na leitura publica: repetir a ultima posicao faria
        o colega acreditar que ela acabou de ser medida. O motivo continua
        disponivel em last_output.sample_status e a saude em last_output.health.
        """
        flags = InputFlags.HAS_VALUE
        if raw is None or not math.isfinite(raw):
            raw, flags = None, InputFlags(0)
        elif raw <= -32760 or raw >= 32760:
            flags |= InputFlags.SATURATED
        self.last_output = self.state.update_raw(
            int(qpc_ns), None if raw is None else int(raw), flags)
        return self.last_output.angle_deg if self.last_output.accepted else math.nan
