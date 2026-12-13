"""Controle de parada graciosa (pausa) dos experimentos via SIGTERM/SIGINT.

Fluxo:
- 1º sinal: marca a parada; os laços longos (síntese DC, avaliação, orquestrador)
  terminam a unidade atual, salvam checkpoint e encerram limpo.
- 2º sinal: força a interrupção imediata (KeyboardInterrupt). Ainda assim o
  último checkpoint periódico (a cada 10/25/50 iterações) continua válido.
"""

from __future__ import annotations

import signal

EXIT_PAUSED = 75

_stop = False


class StopRequested(Exception):
    """Levantada nos pontos seguros quando uma pausa foi solicitada."""


def _handler(signum: int, _frame: object) -> None:
    global _stop
    if _stop:
        raise KeyboardInterrupt(f"sinal {signum} repetido: interrupção forçada")
    _stop = True
    print(f"\n[PAUSA] Sinal {signum} recebido — parando no próximo ponto seguro...", flush=True)


def install_handlers() -> None:
    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def stop_requested() -> bool:
    return _stop


def check_stop(where: str = "") -> None:
    if _stop:
        raise StopRequested(where)
