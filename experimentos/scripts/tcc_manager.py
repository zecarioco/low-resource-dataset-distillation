#!/usr/bin/env python3
"""Gerenciador autônomo dos experimentos do TCC (start, pause, status, watch, log, audit).

Reproduz integralmente a rotina operacional:
- Sempre --profile full (K=1000, batch_real=256)
- Retomada automática via checkpoints atômicos (.resume.pt) e eval_results.csv
- Pausa graciosa (SIGTERM -> salva checkpoint exato da iteração atual e verifica GPU 0%)
- Agendamento de parada limpa (--until HH:MM, com margem de segurança para salvar checkpoint)
- Commit + push automático por marco concluído (Conventional Commits PT-BR)
- Telemetria completa (GPU, CPU Tctl, SSD NVMe, RAM, AC) + horas restantes em (Xd Yh)
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT_EXP = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT_EXP.parent
VENV_PY = ROOT_EXP / ".venv" / "bin" / "python"
RES_DIR = ROOT_EXP / "results"
DS_DIR = RES_DIR / "datasets"
LOG_FILE = RES_DIR / "runner.log"
PID_FILE = RES_DIR / ".runner.pid"
WATCHDOG_PID_FILE = RES_DIR / ".watchdog.pid"
UNTIL_FILE = RES_DIR / ".runner.until"

# Tempos calibrados empiricamente na RTX 4050 Laptop (60 W AC, --profile full)
EST_SYNTH_SEC = {
    1: 373.0,
    10: 9470.0,
    50: 44280.0,      # 12,30 h medidos
    100: 93600.0,     # ~26,0 h estimados (atualizado ao vivo quando DC IPC=100 roda)
}
EST_BASELINE_EVAL_IPC_SEC = {
    1: 120.0,
    10: 1200.0,
    50: 9850.0,       # 2h44 medidos (180 modelos)
    100: 18720.0,     # ~5,2 h estimados (180 modelos)
}
EST_DC_EVAL_SEED_SEC = {
    1: 20.0,
    10: 320.0,
    50: 1550.0,       # ~25 min medidos (30 modelos: 3 archs x 10 evals)
    100: 3000.0,      # ~50 min estimados
}


def _fmt_hours_dh(sec: float) -> str:
    sec = max(0.0, sec)
    hours = sec / 3600.0
    total_min = int(round(sec / 60.0))
    days, rem_min = divmod(total_min, 1440)
    h, m = divmod(rem_min, 60)
    if days > 0:
        dh = f"{days}d {h}h" if m < 10 else f"{days}d {h}h {m:02d}m"
    else:
        dh = f"0d {h}h {m:02d}m"
    return f"~{hours:.1f} h ({dh})"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # Confirma que não é zumbi
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            parts = stat_path.read_text(encoding="utf-8", errors="ignore").split()
            if len(parts) > 2 and parts[2] == "Z":
                return False
        except OSError:
            pass
    return True


def _read_pid(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def _safe_unlink(path: Path) -> None:
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _cleanup_stale_files() -> None:
    if not _pid_alive(_read_pid(PID_FILE)):
        _safe_unlink(PID_FILE)
        _safe_unlink(UNTIL_FILE)
    if not _pid_alive(_read_pid(WATCHDOG_PID_FILE)):
        _safe_unlink(WATCHDOG_PID_FILE)


def _read_ac_online() -> str:
    for p in sorted(Path("/sys/class/power_supply").glob("AC*/online")):
        try:
            v = p.read_text(encoding="utf-8").strip()
            return "conectado" if v == "1" else "BATERIA (CONECTE NA TOMADA!)"
        except OSError:
            pass
    return "desconhecido"


def _read_gpu_line() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        if len(parts) == 6:
            return f"{parts[0]} | {parts[1]} °C | {parts[2]} | {parts[3]} | VRAM {parts[4]} / {parts[5]}"
        return out
    except Exception:
        return "indisponível"


def _read_cpu_ssd_temps() -> tuple[str, str]:
    cpu_t, ssd_t = "?", "?"
    try:
        out = subprocess.check_output(["sensors"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Tctl:"):
                cpu_t = line.split()[1].lstrip("+")
            elif line.startswith("Composite:"):
                ssd_t = line.split()[1].lstrip("+")
    except Exception:
        pass
    return cpu_t, ssd_t


def _read_ram_line() -> str:
    try:
        out = subprocess.check_output(["free", "-m"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Mem"):
                p = line.split()
                total = float(p[1]) / 1024.0
                used = float(p[2]) / 1024.0
                avail = float(p[6]) / 1024.0
                return f"{used:.2f} / {total:.2f} GiB ({avail:.2f} GiB disponíveis)"
    except Exception:
        pass
    return "?"


def _parse_live_dc_speed(log_path: Path) -> tuple[int, int, int, float] | None:
    """Retorna (ipc, seed, k_atual, sec_per_it) se o log indicar síntese DC ativa."""
    if not log_path.exists():
        return None
    try:
        data = log_path.read_bytes()[-12000:].decode("utf-8", errors="ignore")
    except OSError:
        return None
    matches = re.findall(
        r"DC IPC=(\d+)\s+seed=(\d+):.*?(\d+)/1000\s+\[[^\]]*?([\d.]+)s/it",
        data,
    )
    if not matches:
        return None
    ipc, seed, k_cur, sp = matches[-1]
    return int(ipc), int(seed), int(k_cur), float(sp)


def _last_meaningful_log(log_path: Path) -> str:
    if not log_path.exists():
        return "(sem log ainda)"
    try:
        raw = log_path.read_bytes()[-16000:].decode("utf-8", errors="ignore")
    except OSError:
        return "(erro ao ler log)"
    # Divide por \n ou \r (por causa do tqdm) e pega a última linha não vazia
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", raw) if ln.strip()]
    return lines[-1] if lines else "(log vazio)"


def _compute_progress_and_eta(live_dc: tuple[int, int, int, float] | None = None) -> dict:
    import pandas as pd
    import torch

    eval_csv = RES_DIR / "eval_results.csv"
    df = pd.read_csv(eval_csv) if eval_csv.exists() and eval_csv.stat().st_size > 0 else pd.DataFrame()

    def count_eval(method: str, ipc: int, seed: int | None = None) -> int:
        if df.empty:
            return 0
        m = (df["method"] == method) & (df["ipc"] == ipc)
        if seed is not None:
            m = m & (df["syn_seed"] == seed)
        return int(m.sum())

    def is_dc_done(ipc: int, seed: int) -> bool:
        p = DS_DIR / f"dc_ipc{ipc}_seed{seed}.pt"
        if not p.exists():
            return False
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
            return int(ckpt.get("K", -1)) == 1000
        except Exception:
            return False

    def resume_info(ipc: int, seed: int) -> tuple[int, float] | None:
        p = DS_DIR / f"dc_ipc{ipc}_seed{seed}.resume.pt"
        if not p.exists():
            return None
        try:
            c = torch.load(p, map_location="cpu", weights_only=False)
            return int(c.get("iter", 0)), float(c.get("elapsed_sec", 0.0))
        except Exception:
            return None

    # Ajusta estimativa de IPC=100 caso tenhamos medição real ao vivo no log
    synth_sec = dict(EST_SYNTH_SEC)
    if live_dc is not None:
        l_ipc, _l_seed, _l_k, l_sp = live_dc
        if l_sp > 0.1:
            synth_sec[l_ipc] = l_sp * 1000.0

    rem_total_low = 0.0
    rem_total_high = 0.0
    active_stage_sec = 0.0
    active_stage_label = ""
    resumes: list[str] = []
    block_lines: list[str] = []

    for ipc in (1, 10, 50, 100):
        base_done = count_eval("random", ipc) + count_eval("herding", ipc)
        base_target = 180
        base_rem_frac = max(0.0, (base_target - base_done) / base_target)
        base_rem_sec = base_rem_frac * EST_BASELINE_EVAL_IPC_SEC[ipc]
        rem_total_low += base_rem_sec
        rem_total_high += base_rem_sec * 1.08

        dc_eval_done = count_eval("dc", ipc)
        dc_seeds_done = 0
        ipc_dc_rem_low = 0.0
        ipc_dc_rem_high = 0.0

        for s in (0, 1, 2):
            if is_dc_done(ipc, s):
                dc_seeds_done += 1
            else:
                r = resume_info(ipc, s)
                k_done = r[0] if r else 0
                if live_dc and live_dc[0] == ipc and live_dc[1] == s:
                    k_done = max(k_done, live_dc[2])
                if r:
                    resumes.append(f"DC IPC={ipc} seed={s}: k={r[0]}/1000 ({r[1]/60:.1f} min acum.)")
                frac = max(0.0, (1000 - k_done) / 1000.0)
                s_low = frac * synth_sec[ipc]
                s_high = s_low * (1.0 if (live_dc and live_dc[0] == ipc) or ipc <= 50 else 1.12)
                ipc_dc_rem_low += s_low
                ipc_dc_rem_high += s_high
                if not active_stage_label and base_done >= base_target:
                    ev_rem = max(0, 30 - count_eval("dc", ipc, s)) / 30.0 * EST_DC_EVAL_SEED_SEC[ipc]
                    active_stage_label = f"DC IPC={ipc} seed={s} (+ evals)"
                    active_stage_sec = s_low + ev_rem

            ev_s_done = count_eval("dc", ipc, s)
            ev_s_rem = max(0, 30 - ev_s_done) / 30.0 * EST_DC_EVAL_SEED_SEC[ipc]
            ipc_dc_rem_low += ev_s_rem
            ipc_dc_rem_high += ev_s_rem

        if not active_stage_label and base_done < base_target:
            active_stage_label = f"Baselines IPC={ipc} ({base_done}/{base_target} modelos)"
            active_stage_sec = base_rem_sec

        rem_total_low += ipc_dc_rem_low
        rem_total_high += ipc_dc_rem_high

        status_icon = "OK" if (base_done >= base_target and dc_seeds_done == 3 and dc_eval_done >= 90) else ".."
        block_lines.append(
            f"  [{status_icon}] IPC={ipc:3d} | Baselines: {base_done:3d}/180 | DC síntese: {dc_seeds_done}/3 | DC evals: {dc_eval_done:2d}/90"
        )

    return {
        "rem_total_low": rem_total_low,
        "rem_total_high": rem_total_high,
        "active_stage_label": active_stage_label or "Tudo concluído!",
        "active_stage_sec": active_stage_sec,
        "resumes": resumes,
        "block_lines": block_lines,
    }


def _parse_until_epoch(hhmm: str) -> tuple[float, datetime]:
    m = re.fullmatch(r"(\d{1,2})[:h.](\d{2})", hhmm.strip())
    if not m:
        raise ValueError(f"Formato inválido para --until: '{hhmm}'. Use HH:MM (ex.: 06:45 ou 13:40).")
    hour, minute = int(m.group(1)), int(m.group(2))
    now = datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now + timedelta(minutes=2):
        target += timedelta(days=1)
    return target.timestamp(), target


def _stop_watchdog() -> None:
    wpid = _read_pid(WATCHDOG_PID_FILE)
    if _pid_alive(wpid):
        try:
            os.kill(wpid, signal.SIGTERM)
        except OSError:
            pass
    WATCHDOG_PID_FILE.unlink(missing_ok=True)
    UNTIL_FILE.unlink(missing_ok=True)


def cmd_start(args: argparse.Namespace) -> None:
    _cleanup_stale_files()
    existing = _read_pid(PID_FILE)
    if _pid_alive(existing):
        print(f"[JÁ RODANDO] Processo ativo com PID={existing}. Use './tcc status' ou './tcc pause'.")
        sys.exit(0)

    ac = _read_ac_online()
    if "BATERIA" in ac:
        print(f"⚠️  AVISO: Notebook na {ac} — conecte o carregador para 60–75 W!")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    ipcs = [str(x) for x in args.ipcs]
    cmd = [
        str(VENV_PY),
        "-u",
        str(ROOT_EXP / "scripts" / "run_phase3.py"),
        "--profile",
        "full",
        "--ipcs",
        *ipcs,
        "--skip-mtt",
        "--skip-whole",
    ]
    if not args.no_push:
        cmd.append("--auto-push")

    header = f"\n===== INÍCIO {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | cmd={' '.join(cmd)} =====\n"
    log_fp = LOG_FILE.open("a", encoding="utf-8")
    log_fp.write(header)
    log_fp.flush()

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_EXP),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    PID_FILE.write_text(f"{proc.pid}\n", encoding="utf-8")

    until_msg = ""
    if args.until:
        target_ts, target_dt = _parse_until_epoch(args.until)
        # Dispara pausa graciosa 2 min antes do limite para dar folga de gravar checkpoint (k+1)
        trigger_ts = max(time.time() + 10.0, target_ts - 120.0)
        UNTIL_FILE.write_text(target_dt.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
        wproc = subprocess.Popen(
            [str(VENV_PY), str(Path(__file__).resolve()), "_watchdog", str(proc.pid), str(int(trigger_ts))],
            cwd=str(ROOT_EXP),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        WATCHDOG_PID_FILE.write_text(f"{wproc.pid}\n", encoding="utf-8")
        until_msg = f" | parada limpa agendada para antes de {target_dt.strftime('%d/%m %H:%M')}"

    print(f"[INICIADO] PID={proc.pid} | perfil=full (K=1000, batch_real=256) | auto_push={not args.no_push}{until_msg}")
    print(f"           AC: {ac} | Log: {LOG_FILE}")
    print("           Use './tcc stts' para telemetria, './tcc log' para acompanhar ou './tcc pausa' para parar limpo.")


def cmd_watchdog(args: argparse.Namespace) -> None:
    target_pid = int(args.pid)
    trigger_ts = float(args.trigger_ts)
    while time.time() < trigger_ts:
        if not _pid_alive(target_pid):
            UNTIL_FILE.unlink(missing_ok=True)
            WATCHDOG_PID_FILE.unlink(missing_ok=True)
            return
        time.sleep(min(30.0, max(1.0, trigger_ts - time.time())))
    if _pid_alive(target_pid):
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(f"\n[WATCHDOG {datetime.now().strftime('%H:%M:%S')}] Horário limite atingido — enviando pausa graciosa (SIGTERM)...\n")
        try:
            os.kill(target_pid, signal.SIGTERM)
        except OSError:
            pass
    UNTIL_FILE.unlink(missing_ok=True)
    WATCHDOG_PID_FILE.unlink(missing_ok=True)


def cmd_pause(args: argparse.Namespace) -> None:
    _cleanup_stale_files()
    _stop_watchdog()
    pid = _read_pid(PID_FILE)
    if not _pid_alive(pid):
        print("[PAUSADO] Nenhum experimento rodando no momento.")
        print(f"          GPU: {_read_gpu_line()}")
        return

    assert pid is not None
    if args.force:
        print(f"[FORÇA] Enviando SIGKILL ao PID={pid}...")
        os.kill(pid, signal.SIGKILL)
    else:
        print(f"[PAUSA GRACIOSA] Enviando SIGTERM ao PID={pid} (aguardando fim da iteração/seed atual para salvar checkpoint exato)...")
        os.kill(pid, signal.SIGTERM)
        t0 = time.time()
        timeout = 180.0
        while _pid_alive(pid) and (time.time() - t0) < timeout:
            elapsed = int(time.time() - t0)
            print(f"\r  Aguardando encerramento limpo... {elapsed}s (Ctrl+C não cancela o salvamento)", end="", flush=True)
            time.sleep(2.0)
        print()
        if _pid_alive(pid):
            print("[AVISO] Tempo limite de 180s excedido — enviando SIGTERM novamente para encerrar.")
            os.kill(pid, signal.SIGTERM)
            time.sleep(3.0)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)

    PID_FILE.unlink(missing_ok=True)
    time.sleep(1.0)
    print(f"[PAUSA CONCLUÍDA {datetime.now().strftime('%H:%M:%S')}] GPU livre: {_read_gpu_line()}")

    # Valida checkpoints .resume.pt no disco
    import torch

    resumes = sorted(DS_DIR.glob("*.resume.pt"))
    if resumes:
        print("Checkpoints .resume.pt validados:")
        for rp in resumes:
            try:
                c = torch.load(rp, map_location="cpu", weights_only=False)
                print(f"  - {rp.name}: k={c['iter']}/{c['K_target']} ({c['elapsed_sec']/60:.2f} min acumulados)")
            except Exception as exc:
                print(f"  - {rp.name}: ERRO ao validar ({exc})")


def cmd_status(_args: argparse.Namespace) -> None:
    _cleanup_stale_files()
    pid = _read_pid(PID_FILE)
    running = _pid_alive(pid)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    until_str = UNTIL_FILE.read_text(encoding="utf-8").strip() if UNTIL_FILE.exists() else ""

    state = f"RODANDO (PID {pid})" if running else "PAUSADO"
    if running and until_str:
        state += f" | parada agendada: {until_str}"

    cpu_t, ssd_t = _read_cpu_ssd_temps()
    live_dc = _parse_live_dc_speed(LOG_FILE) if running else None
    prog = _compute_progress_and_eta(live_dc)

    print(f"=== Status TCC ({now_str}) | {state} ===")
    print(f"  GPU : {_read_gpu_line()} | AC: {_read_ac_online()}")
    print(f"  CPU : Tctl {cpu_t} | SSD: {ssd_t} | RAM: {_read_ram_line()}")
    print(f"  Log : {_last_meaningful_log(LOG_FILE)}")
    if prog["resumes"]:
        print("  Checkpoints ativos:")
        for r in prog["resumes"]:
            print(f"    • {r}")
    print("  Progresso por IPC (--profile full):")
    for bl in prog["block_lines"]:
        print(bl)
    print("  Tempo restante estimado:")
    if prog["active_stage_sec"] > 0:
        print(f"    • Etapa atual ({prog['active_stage_label']}): {_fmt_hours_dh(prog['active_stage_sec'])}")
    if prog["rem_total_low"] <= 1.0:
        print("    • Total geral: 0 h — TUDO CONCLUÍDO!")
    elif abs(prog["rem_total_high"] - prog["rem_total_low"]) < 1800:
        print(f"    • Fechar tudo (até IPC=100): {_fmt_hours_dh(prog['rem_total_low'])}")
    else:
        print(
            f"    • Fechar tudo (até IPC=100): {_fmt_hours_dh(prog['rem_total_low'])} "
            f"a {_fmt_hours_dh(prog['rem_total_high'])}"
        )


def cmd_watch(args: argparse.Namespace) -> None:
    interval = max(5, int(args.minutes * 60))
    print(f"[WATCH] Atualizando status a cada {args.minutes:g} min (Ctrl+C para sair)...\n")
    try:
        while True:
            cmd_status(args)
            print("-" * 78, flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[WATCH] Encerrado.")


def cmd_log(args: argparse.Namespace) -> None:
    if not LOG_FILE.exists():
        print(f"Log ainda não existe: {LOG_FILE}")
        return
    subprocess.run(["tail", "-n", str(args.lines), "-f", str(LOG_FILE)])


def cmd_audit(_args: argparse.Namespace) -> None:
    import pandas as pd

    eval_csv = RES_DIR / "eval_results.csv"
    syn_csv = RES_DIR / "synthesis_log.csv"
    df = pd.read_csv(eval_csv)
    dups = int(df.duplicated(subset=["method", "ipc", "syn_seed", "arch", "eval_seed"]).sum())
    print(f"=== eval_results.csv: {len(df)} linhas | NaNs={int(df.isna().sum().sum())} | duplicatas={dups} ===")
    grp = (
        df.groupby(["ipc", "method", "arch"])
        .agg(n=("test_acc", "count"), acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"))
        .reset_index()
    )
    print(grp.to_string(index=False))
    if syn_csv.exists():
        syn = pd.read_csv(syn_csv)
        print(f"\n=== synthesis_log.csv: {len(syn)} linhas | NaNs={int(syn.isna().sum().sum())} ===")
    subprocess.run(["df", "-h", str(REPO_DIR)])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="./tcc",
        description="Gerenciador autônomo dos experimentos do TCC (pausa graciosa, checkpoint, telemetria e auto-push).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", aliases=["continua", "run"], help="Inicia ou retoma experimentos (--profile full)")
    p_start.add_argument("--until", type=str, default=None, help="Para limpo antes do horário HH:MM (ex.: 06:45, 13:40)")
    p_start.add_argument("--ipcs", nargs="+", type=int, default=[1, 10, 50, 100], help="IPCs a executar (padrão: 1 10 50 100)")
    p_start.add_argument("--no-push", action="store_true", help="Desativa commit + push automático por marco")

    p_pause = sub.add_parser("pause", aliases=["pausa", "stop"], help="Pausa com segurança salvando o checkpoint atual")
    p_pause.add_argument("--force", action="store_true", help="Força SIGKILL imediato (mantém último checkpoint periódico)")

    sub.add_parser("status", aliases=["stts"], help="Mostra GPU, CPU, SSD, RAM, progresso e tempo restante (Xd Yh)")

    p_watch = sub.add_parser("watch", help="Exibe status periodicamente no terminal")
    p_watch.add_argument("minutes", nargs="?", type=float, default=5.0, help="Intervalo em minutos (padrão: 5)")

    p_log = sub.add_parser("log", help="Acompanha o log ao vivo (tail -f)")
    p_log.add_argument("-n", "--lines", type=int, default=40)

    sub.add_parser("audit", help="Audita integridade dos CSVs, NaNs, duplicatas e espaço em disco")

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("pid", type=int)
    p_wd.add_argument("trigger_ts", type=float)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd in ("start", "continua", "run"):
        cmd_start(args)
    elif args.cmd in ("pause", "pausa", "stop"):
        cmd_pause(args)
    elif args.cmd in ("status", "stts"):
        cmd_status(args)
    elif args.cmd == "watch":
        cmd_watch(args)
    elif args.cmd == "log":
        cmd_log(args)
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "_watchdog":
        cmd_watchdog(args)


if __name__ == "__main__":
    main()
