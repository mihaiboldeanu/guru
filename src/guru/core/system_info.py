"""Cross-platform system information utilities.

Provides memory, load, and disk stats without hardcoding /proc/meminfo.
"""

import os
import platform
import subprocess
from guru.core.logging import get_logger

logger = get_logger(__name__)


def get_system_memory_mb() -> dict:
    """Get system memory info in a cross-platform way.

    Returns dict with keys: avail_mb, swap_total_mb, swap_free_mb
    (missing keys mean the metric is unavailable on this platform).
    """
    system = platform.system()

    if system == "Linux":
        return _read_proc_meminfo()
    if system == "Darwin":
        return _read_macos_memory()
    if system == "Windows":
        return _read_windows_memory()

    logger.debug("unsupported platform for memory info: %s", system)
    return {}


def get_system_load() -> float | None:
    """Get 1-minute load average, or None if unavailable."""
    try:
        return os.getloadavg()[0]
    except (OSError, AttributeError):
        return None


def get_disk_free_bytes(path: str = "/") -> int:
    """Return free disk space in bytes at given path."""
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except Exception as e:
        logger.debug("cannot read disk stats for %r: %r", path, e)
        return 0


def get_rss_mb() -> float:
    """Return process RSS in MB via resource module."""
    import resource
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return rusage.ru_maxrss / 1024


def compute_death_risk(
    rss_mb: float,
    disk_free_gb: float,
    *,
    system: dict | None = None,
) -> tuple[int, dict]:
    """Compute a 0-100 death-risk score from system metrics.

    Returns (risk_score, enriched_system_dict).
    """
    if system is None:
        system = {}

    risk = 0
    avail = system.get("avail_mb", 9999)

    if avail < 2048:
        risk += int((2048 - avail) / 2048 * 40)

    swap_used = system.get("swap_total_mb", 0) - system.get("swap_free_mb", 0)
    if swap_used > 100:
        risk += min(25, int(swap_used / 500 * 25))

    if disk_free_gb < 5:
        risk += int((5 - disk_free_gb) / 5 * 20)

    load1 = get_system_load()
    if load1 is not None:
        ncpu = os.cpu_count() or 1
        if load1 > ncpu * 0.9:
            risk += 10

    if rss_mb > 512:
        risk += min(5, int((rss_mb - 512) / 1024 * 5))

    system["swap_used_mb"] = round(swap_used, 1)
    return min(100, risk), system


# --- Platform-specific readers ---

def _read_proc_meminfo() -> dict:
    """Read /proc/meminfo on Linux."""
    result = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    result['avail_mb'] = round(int(line.split()[1]) / 1024, 1)
                elif line.startswith('SwapTotal:'):
                    result['swap_total_mb'] = round(int(line.split()[1]) / 1024, 1)
                elif line.startswith('SwapFree:'):
                    result['swap_free_mb'] = round(int(line.split()[1]) / 1024, 1)
    except Exception as e:
        logger.debug("cannot read /proc/meminfo: %r", e)
    return result


def _read_macos_memory() -> dict:
    """Read memory info on macOS via sysctl."""
    result = {}
    try:
        def _sysctl(name: str) -> int | None:
            try:
                out = subprocess.check_output(
                    ['sysctl', '-n', name], stderr=subprocess.DEVNULL, timeout=5
                )
                return int(out.decode().strip())
            except (subprocess.CalledProcessError, ValueError, subprocess.TimeoutExpired):
                return None

        mem_size = _sysctl('hw.memsize')
        if mem_size:
            result['total_mb'] = round(mem_size / (1024 ** 2), 1)

        vm_stats = _sysctl('vm.page_page_free')
        if vm_stats:
            page_size = _sysctl('hw.pagesize') or 4096
            result['avail_mb'] = round(vm_stats * page_size / (1024 ** 2), 1)

        swap_total = _sysctl('vm.swapusage')
        if swap_total:
            # Output like: "total = 4.00M  used = 0.00M  free = 4.00M"
            parts = swap_total.decode() if isinstance(swap_total, bytes) else str(swap_total)
            for part in parts.split():
                if part.startswith('total'):
                    val = parts.split('total')[1].split()[0].replace('=', '').replace('M', '')
                    try:
                        result['swap_total_mb'] = round(float(val), 1)
                    except ValueError:
                        pass
    except Exception as e:
        logger.debug("cannot read macOS memory: %r", e)
    return result


def _read_windows_memory() -> dict:
    """Read memory info on Windows via WMI (if available)."""
    result = {}
    try:
        out = subprocess.check_output(
            ['powershell', '-Command',
             '(Get-CimInstance Win32_OperatingSystem).'
             'FreePhysicalMemory',
             '(Get-CimInstance Win32_OSData).'
             'FreeVirtualMemory'],
            stderr=subprocess.DEVNULL, timeout=10
        )
        lines = out.decode().strip().split('\n')
        if len(lines) >= 1:
            result['avail_mb'] = round(int(lines[0].strip()) / 1024, 1)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
        pass
    except Exception as e:
        logger.debug("cannot read Windows memory: %r", e)
    return result
