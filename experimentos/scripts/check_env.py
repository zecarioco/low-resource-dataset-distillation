"""Verificação de sanidade do ambiente PyTorch + CUDA na GPU local."""

import platform
import sys
import torch


def main() -> None:
    print("=== Verificação do Ambiente Experimental ===")
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")
    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA OK?: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("[AVISO] CUDA não disponível! Verifique driver/instalação do PyTorch.")
        sys.exit(1)

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_mb = props.total_memory / (1024 ** 2)
    print(f"GPU:      {props.name}")
    print(f"VRAM:     {total_mb:.1f} MiB ({total_mb / 1024:.2f} GB)")
    print(f"CUDA ver: {torch.version.cuda}")
    print(f"cuDNN:    {torch.backends.cudnn.version()}")

    # Teste rápido de forward + backward + medição de pico de VRAM
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(64, 3, 32, 32, device=device)
    conv = torch.nn.Sequential(
        torch.nn.Conv2d(3, 128, kernel_size=3, padding=1),
        torch.nn.InstanceNorm2d(128, affine=True),
        torch.nn.ReLU(inplace=True),
        torch.nn.AvgPool2d(2),
    ).to(device)
    y = conv(x)
    loss = y.pow(2).mean()
    loss.backward()
    torch.cuda.synchronize(device)

    alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    print(f"Teste Conv2d+InstanceNorm+AvgPool: OK | Pico VRAM alocada={alloc_mb:.1f} MB | reservada={res_mb:.1f} MB")


if __name__ == "__main__":
    main()
