# Hardware and environment

Inspection date: 2026-12-05, before this project installed llama.cpp or MedGemma.

| Item | Measured value |
|---|---|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super |
| Ubuntu | 24.04.5 LTS |
| L4T | R39 revision 2.2, package nvidia-l4t-core 39.2.2-20261112230500 |
| Kernel | 6.8.12-1029-tegra |
| CUDA | 13.2, V13.2.86, nvcc at `/usr/local/cuda/bin/nvcc` |
| Driver | 595.113 |
| GPU | Orin (nvgpu), compute capability 8.7 |
| CPU | 6x Cortex-A78AE, max 1728 MHz |
| Physical DRAM | 8192 MiB in the firmware map `0x80000000`–`0x27fffffff` |
| MemTotal | 7599232 kB (7421 MiB, 7.25 GiB) |
| MemAvailable at inspection | about 6.1 GiB |
| tegrastats RAM | 1465/7421 MB while idle |
| Swap | `/swapfile` 16 GB and `/swapfile2` 48 GB; about 512 kB used |
| Disk | 233 GB NVMe, 120 GB free after the earlier cleanup |
| Power mode | MAXN_SUPER (nvpmodel mode 2). Already the high-power mode. Not changed. |
| Idle temperatures | CPU, GPU, and SoC about 47 C |
| Idle power | VDD_IN 4440 mW on the tegrastats sample |
| GPU utilization | 0% while idle |
| Existing llama.cpp | none |
| Existing GGUF | none |
| Existing project virtualenv | none before this lab |

Shared GPU memory is the same DRAM. `nvidia-smi` does not report a separate GPU memory total.

The 771 MiB below 8.00 GiB is firmware holes (329 MiB) plus pages reserved by the kernel (442 MiB). CMA is 256 MiB and is already inside MemTotal. It is not safe extra RAM. Swap is not physical memory.

Thermal throttling was not reported by tegrastats. The monitor records that as unavailable rather than inferring it from frequency.

Background memory at inspection included Cursor, the agent, dockerd, containerd, and a running Ollama service with no models loaded. Those processes were left in place.
