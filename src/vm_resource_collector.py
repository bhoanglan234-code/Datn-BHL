#!/usr/bin/env python3
import os
import re
import json
import time
import socket
import argparse
import subprocess

# Tim tien trinh QEMU dang chay may ao OpenStack tren host hien tai
def find_qemu_process():
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
            if b"qemu-system" in raw and b"instance-" in raw:
                cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                return pid, cmdline
        except Exception:
            continue
    return None, ""

# Lay ten domain libvirt (vi du: instance-00000001), so vCPU va tong RAM
def parse_vm_specs(cmdline, default_vcpus, default_ram_mb):
    vcpus = default_vcpus
    ram_mb = default_ram_mb
    dom_name = None

    m_dom = re.search(r"(instance-[0-9a-fA-F]+)", cmdline)
    if m_dom:
        dom_name = m_dom.group(1)

    m_smp = re.search(r"-smp\s+(\d+)", cmdline)
    if m_smp:
        vcpus = max(1, int(m_smp.group(1)))

    m_ram_k = re.search(r"-m\s+size=(\d+)k", cmdline)
    m_ram_m = re.search(r"-m\s+(\d+)", cmdline)
    if m_ram_k:
        ram_mb = max(256.0, int(m_ram_k.group(1)) / 1024.0)
    elif m_ram_m:
        ram_mb = max(256.0, float(m_ram_m.group(1)))

    return dom_name, vcpus, ram_mb

# Tinh tong tick CPU tu /proc/<pid>/stat
def read_cpu_ticks(pid):
    with open(f"/proc/{pid}/stat", "r") as f:
        content = f.read()
    right_paren = content.rindex(")")
    fields = content[right_paren + 2:].split()
    utime = int(fields[11])
    stime = int(fields[12])
    return utime + stime

# Uu tien doc RAM thuc ben trong Guest OS qua virtio-balloon (virsh dommemstat)
def read_guest_ram_mb(dom_name, pid, default_total_mb):
    if dom_name:
        try:
            out = subprocess.check_output(
                ["virsh", "-c", "qemu:///system", "-r", "dommemstat", dom_name],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                text=True
            )
            stats = {}
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    stats[parts[0]] = float(parts[1])

            # Trong libvirt: available = MemTotal cua guest, usable = MemAvailable cua guest
            total_kb = stats.get("available") or stats.get("actual")
            free_kb = stats.get("usable") if "usable" in stats else stats.get("unused")
            if total_kb and total_kb > 0 and free_kb is not None:
                used_kb = max(0.0, total_kb - free_kb)
                return used_kb / 1024.0, total_kb / 1024.0
        except Exception:
            pass

    # Phuong an du phong neu khong doc duoc virtio-balloon
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return kb / 1024.0, default_total_mb
    return 0.0, default_total_mb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vm-name", required=True, help="Ten may ao: VM1 hoac VM2")
    parser.add_argument("--default-vcpus", type=int, default=1)
    parser.add_argument("--default-ram-mb", type=float, default=2048.0)
    args = parser.parse_args()

    host = socket.gethostname()
    pid, cmdline = find_qemu_process()
    if pid is None:
        return

    dom_name, vcpus, ram_total_default = parse_vm_specs(cmdline, args.default_vcpus, args.default_ram_mb)
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])

    now_ts = time.time()
    now_ticks = read_cpu_ticks(pid)
    ram_used_mb, ram_total_mb = read_guest_ram_mb(dom_name, pid, ram_total_default)
    ram_pct = max(0.0, min(100.0, (ram_used_mb / ram_total_mb) * 100.0))

    # Luu trang thai theo UID de tranh loi phan quyen giua user stack va user telegraf
    state_file = f"/tmp/vm_res_state_{args.vm_name}_{os.getuid()}.json"
    cpu_pct = 0.0
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                prev = json.load(f)
            if prev.get("pid") == pid:
                dt = now_ts - prev.get("ts", now_ts)
                dticks = now_ticks - prev.get("ticks", now_ticks)
                if dt > 0.1 and dticks >= 0:
                    cpu_pct = ((dticks / clk_tck) / (dt * vcpus)) * 100.0
                    cpu_pct = max(0.0, min(100.0, cpu_pct))
        except Exception:
            pass

    try:
        with open(state_file, "w") as f:
            json.dump({"pid": pid, "ts": now_ts, "ticks": now_ticks}, f)
    except Exception:
        pass

    # Xuat dinh dang Influx Line Protocol cho Telegraf inputs.exec
    print(
        f"vm_resources,vm={args.vm_name},host={host} "
        f"cpu_usage_percent={cpu_pct:.2f},"
        f"ram_usage_percent={ram_pct:.2f},"
        f"ram_used_mb={ram_used_mb:.2f},"
        f"ram_total_mb={ram_total_mb:.2f},"
        f"vcpus={vcpus}i"
    )

if __name__ == "__main__":
    main()
