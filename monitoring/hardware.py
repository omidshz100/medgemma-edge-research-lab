"""Jetson measurements. Missing sensors are recorded as unavailable, not guessed."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def meminfo() -> dict:
    data = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        data[key] = int(rest.strip().split()[0])
    total = data.get("MemTotal")
    avail = data.get("MemAvailable")
    swap_total = data.get("SwapTotal")
    swap_free = data.get("SwapFree")
    return {
        "ram_total_mb": None if total is None else total / 1024,
        "ram_available_mb": None if avail is None else avail / 1024,
        "ram_used_mb": None if total is None or avail is None else (total - avail) / 1024,
        "swap_total_mb": None if swap_total is None else swap_total / 1024,
        "swap_used_mb": None if swap_total is None or swap_free is None else (swap_total - swap_free) / 1024,
    }


def _thermal() -> dict:
    out = {}
    root = Path("/sys/class/thermal")
    if not root.exists():
        return out
    for zone in root.glob("thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
            temp = int((zone / "temp").read_text().strip()) / 1000
        except OSError:
            continue
        out[name] = temp
    return out


def _cpu_freq_mhz() -> list[float]:
    freqs = []
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            freqs.append(int(path.read_text().strip()) / 1000)
        except OSError:
            continue
    return freqs


def parse_tegrastats(line: str) -> dict:
    parsed = {"raw": line.strip(), "source": "tegrastats"}
    ram = re.search(r"RAM (\d+)/(\d+)MB", line)
    if ram:
        parsed["tegrastats_ram_used_mb"] = int(ram.group(1))
        parsed["tegrastats_ram_total_mb"] = int(ram.group(2))
    swap = re.search(r"SWAP (\d+)/(\d+)MB", line)
    if swap:
        parsed["tegrastats_swap_used_mb"] = int(swap.group(1))
        parsed["tegrastats_swap_total_mb"] = int(swap.group(2))
    gr3d = re.search(r"GR3D_FREQ (\d+)%", line)
    if gr3d:
        parsed["gpu_util_percent"] = int(gr3d.group(1))
    cpus = re.findall(r"(\d+)%@(\d+)", line)
    if cpus:
        parsed["cpu_util_percent"] = [int(item[0]) for item in cpus]
        parsed["cpu_freq_mhz_tegrastats"] = [int(item[1]) for item in cpus]
    for name, key in (("cpu@", "cpu_temp_c"), ("gpu@", "gpu_temp_c"), ("tj@", "tj_temp_c")):
        match = re.search(rf"{name}([0-9.]+)C", line)
        if match:
            parsed[key] = float(match.group(1))
    power = re.search(r"VDD_IN (\d+)mW", line)
    if power:
        parsed["power_vdd_in_mw"] = int(power.group(1))
    else:
        parsed["power_vdd_in_mw"] = None
        parsed["power_note"] = "VDD_IN was not present in this tegrastats line"
    return parsed


def fast_snapshot() -> dict:
    """RAM, temperatures, and CPU frequency without starting tegrastats."""
    info = meminfo()
    thermal = _thermal()
    info["cpu_temp_c"] = thermal.get("cpu-thermal")
    info["gpu_temp_c"] = thermal.get("gpu-thermal")
    info["thermal_zones_c"] = thermal
    info["cpu_freq_mhz"] = _cpu_freq_mhz()
    info["gpu_util_percent"] = None
    info["power_vdd_in_mw"] = None
    info["thermal_throttling"] = None
    info["thermal_throttling_note"] = "unavailable: tegrastats on this Jetson did not report a throttle flag"
    info["disk"] = _disk()
    return info


def sample_tegrastats(timeout: float = 1.2) -> dict | None:
    try:
        proc = subprocess.run(
            ["tegrastats", "--interval", "1000"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        text = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        line = text.strip().splitlines()
        return parse_tegrastats(line[-1]) if line else None
    except FileNotFoundError:
        return None
    lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
    return parse_tegrastats(lines[-1]) if lines else None


def snapshot() -> dict:
    info = fast_snapshot()
    tegra = sample_tegrastats()
    info["tegrastats"] = tegra
    if tegra:
        info["gpu_util_percent"] = tegra.get("gpu_util_percent")
        info["power_vdd_in_mw"] = tegra.get("power_vdd_in_mw")
        if info.get("cpu_temp_c") is None:
            info["cpu_temp_c"] = tegra.get("cpu_temp_c")
        if info.get("gpu_temp_c") is None:
            info["gpu_temp_c"] = tegra.get("gpu_temp_c")
    else:
        info["gpu_util_note"] = "tegrastats did not return a sample"
    return info


def _disk() -> dict:
    try:
        proc = subprocess.run(["df", "-B1", "/"], capture_output=True, text=True, timeout=5)
        parts = proc.stdout.splitlines()[-1].split()
        total, used, avail = int(parts[1]), int(parts[2]), int(parts[3])
        return {"total_gb": total / 1024**3, "used_gb": used / 1024**3, "avail_gb": avail / 1024**3}
    except (OSError, IndexError, ValueError):
        return {"total_gb": None, "used_gb": None, "avail_gb": None}


def safety_breach(sample: dict, limits: dict) -> str | None:
    avail = sample.get("ram_available_mb")
    if avail is not None and avail < limits["min_mem_available_mb"]:
        return f"available RAM {avail:.0f} MB is below {limits['min_mem_available_mb']} MB"
    swap = sample.get("swap_used_mb")
    if swap is not None and swap > limits["max_swap_used_mb"]:
        return f"swap used {swap:.0f} MB exceeds {limits['max_swap_used_mb']} MB"
    for key, limit_key in (("cpu_temp_c", "max_cpu_temp_c"), ("gpu_temp_c", "max_gpu_temp_c")):
        temp = sample.get(key)
        if temp is not None and temp >= limits[limit_key]:
            return f"{key} {temp:.1f} C reached {limits[limit_key]} C"
    return None
