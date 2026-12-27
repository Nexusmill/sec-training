"""Collect hardware inventory artifact (all volumes, physical vs logical CPU, RAM, GPU) cross-platform."""
import argparse
import csv
import ctypes
import datetime
import io
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile


def parse_nvidia_csv(text):
    rows = []
    for row in csv.reader(io.StringIO(text or "")):
        if not row:
            continue
        rows.append({"name": row[0].strip(), "raw_fields": [x.strip() for x in row[1:]]})
    return rows


def _ram_gb():
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            if not ok or m.ullTotalPhys == 0:
                return None, None
            return round(m.ullTotalPhys / (1024 ** 3), 2), round(m.ullAvailPhys / (1024 ** 3), 2)
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            return None, None
        total_gb = round(pages * page_size / (1024 ** 3), 2) if (pages and pages > 0 and page_size > 0) else None
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES")
        except (ValueError, OSError):
            avail = None
        avail_gb = round(avail * page_size / (1024 ** 3), 2) if (avail is not None and avail >= 0 and page_size > 0) else None
        return total_gb, avail_gb
    except Exception:
        return None, None


def _physical_cores():
    try:
        if os.name == "nt":
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                               capture_output=True, text=True, timeout=25)
            if r.returncode != 0:
                return None
            s = (r.stdout or "").strip()
            return int(float(s)) if s else None
        # POSIX: lscpu Core(s) per socket * Socket(s); never fall back to logical os.cpu_count()
        r = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return None
        mc = re.search(r"Core\(s\) per socket:\s*(\d+)", r.stdout or "")
        ms = re.search(r"Socket\(s\):\s*(\d+)", r.stdout or "")
        if mc and ms:
            return int(mc.group(1)) * int(ms.group(1))
        return None
    except Exception:
        return None


def _parse_proc_mounts(text):
    out = set()
    table = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            # Single-pass unescape of all Linux /proc/mounts octal escapes (\040 space, \011 tab, \012 newline, \134 backslash)
            mp = re.sub(r"\\(040|011|012|134)", lambda m: table[m.group(1)], parts[1])
            if mp.startswith("/"):
                out.add(mp)
    return sorted(out)


def _windows_drive_roots():
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetLogicalDriveStringsW(1023, buf)
        if n and n <= 1023:
            s = "".join(buf[:n])
            roots = sorted({p.strip() for p in s.split("\x00") if p.strip().endswith(":") or ":" in p})
            roots = [p if p.endswith("\\") else p + "\\" for p in roots if ":" in p]
            if roots:
                return sorted(set(roots))
    except Exception:
        pass
    return []


def _drive_roots():
    try:
        if os.name == "nt":
            roots = _windows_drive_roots()
            return [r for r in roots if os.path.exists(r)] or ["C:\\"]
        roots = {"/"}
        try:
            mp = "/proc/mounts"
            if os.path.isfile(mp):
                with open(mp, encoding="utf-8", errors="replace") as fh:
                    for r in _parse_proc_mounts(fh.read()):
                        if os.path.isdir(r):
                            roots.add(r)
        except OSError:
            pass
        vols = "/Volumes"
        if os.path.isdir(vols):
            try:
                for name in os.listdir(vols):
                    p = os.path.join(vols, name)
                    if os.path.isdir(p):
                        roots.add(p)
            except OSError:
                pass
        return sorted(roots)
    except Exception:
        return ["/"] if os.name != "nt" else ["C:\\"]


def _atomic_write(p: pathlib.Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


def collect_inventory():
    tot_gb, avail_gb = _ram_gb()
    drives = {}
    for d in _drive_roots():
        try:
            u = shutil.disk_usage(d)
            drives[d] = {"total_gb": round(u.total / (1024 ** 3), 2), "free_gb": round(u.free / (1024 ** 3), 2)}
        except OSError:
            drives[d] = {"error": "disk_usage unavailable"}
    gpu_q = []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,clocks.max.sm,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        gpu_q = parse_nvidia_csv(r.stdout) if r.returncode == 0 else [{"error": r.stderr.strip() or f"nvidia-smi rc={r.returncode}"}]
    except Exception as exc:
        gpu_q = [{"error": str(exc)}]
    try:
        t = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=20)
        topo = t.stdout if t.returncode == 0 else f"unavailable: {t.stderr.strip()}"
    except Exception as exc:
        topo = f"unavailable: {exc}"
    return {
        "schema": "hardware-inventory-v1",
        "collected_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(), "python_version": sys.version.split()[0],
        "cpu": {"logical_count": os.cpu_count(), "physical_core_sum": _physical_cores()},
        "memory_gb": {"total": tot_gb, "available": avail_gb},
        "drives": drives,
        "gpu_query": gpu_q, "pcie_topo_matrix": topo,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write hardware inventory JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    inv = collect_inventory()
    out = pathlib.Path(args.out)
    _atomic_write(out, (json.dumps(inv, indent=2) + "\n").encode("utf-8"))
    real_gpus = sum(1 for g in inv["gpu_query"] if isinstance(g, dict) and "name" in g)
    err_gpus = len(inv["gpu_query"]) - real_gpus
    print(f"WROTE {out} gpus={real_gpus}" + (f" gpu_errors={err_gpus}" if err_gpus else "")
          + f" logical_cpu={inv['cpu']['logical_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
