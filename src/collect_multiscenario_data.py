import os
import csv
import time
import argparse
from datetime import datetime
import requests

PROMETHEUS_URL = "http://localhost:9090/api/v1/query"

def query_prom(promql, fallback_promql=None):
    try:
        r = requests.get(PROMETHEUS_URL, params={"query": promql}, timeout=2)
        res = r.json().get("data", {}).get("result", [])
        if res:
            return float(res[0]["value"][1]), True
        if fallback_promql:
            r2 = requests.get(PROMETHEUS_URL, params={"query": fallback_promql}, timeout=2)
            res2 = r2.json().get("data", {}).get("result", [])
            if res2:
                return float(res2[0]["value"][1]), True
        return 0.0, True
    except requests.exceptions.RequestException:
        return 0.0, False

def parse_args():
    parser = argparse.ArgumentParser(description="Thu thap du lieu da kich ban tu Prometheus")
    parser.add_argument("--name", type=str, required=True,
                        help="Ten lan chay (vd: train_01_ramp_slow, val_01_step, test_01_ramp)")
    parser.add_argument("--duration", type=int, default=180,
                        help="Thoi gian thu thap tinh bang giay (mac dinh 180s = 90 mau)")
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Chu ky lay mau (mac dinh 2.0 giay)")
    parser.add_argument("--out-dir", type=str, default="/home/stack/devstack/datasets",
                        help="Thu muc luu tap CSV")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.name}.csv")

    q_recv = 'rate(net_bytes_recv{host="controller",interface=~"enp.*"}[10s]) * 8'
    q_recv_fb = 'rate(net_bytes_recv{interface=~"enp.*"}[10s]) * 8'
    q_sent = 'rate(net_bytes_sent{host="controller",interface=~"enp.*"}[10s]) * 8'
    q_sent_fb = 'rate(net_bytes_sent{interface=~"enp.*"}[10s]) * 8'

    print(f"Bat dau thu thap kich ban '{args.name}' trong {args.duration}s (chu ky {args.interval}s)")
    print(f"File luu tai: {out_path}")
    print("Nhan Ctrl + C neu muon dung som.\n")

    t0 = time.time()
    count = 0
    max_recv_m = 0.0
    max_vm1_cpu = 0.0

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "elapsed_s", "timestamp",
            "recv_bps", "recv_mbps", "sent_bps", "sent_mbps",
            "vm1_cpu_pct", "vm2_cpu_pct", "vm1_ram_pct", "vm2_ram_pct"
        ])

        try:
            while True:
                loop_start = time.time()
                elapsed = loop_start - t0
                if args.duration > 0 and elapsed > args.duration:
                    break

                now_str = datetime.now().strftime("%H:%M:%S")
                recv_bps, ok = query_prom(q_recv, q_recv_fb)
                if not ok:
                    print(f"[{now_str}] [LOI] Khong ket noi duoc Prometheus (cong 9090)!")
                    time.sleep(args.interval)
                    continue

                sent_bps, _ = query_prom(q_sent, q_sent_fb)
                vm1_cpu, _ = query_prom('vm_resources_cpu_usage_percent{vm="VM1"}')
                vm2_cpu, _ = query_prom('vm_resources_cpu_usage_percent{vm="VM2"}')
                vm1_ram, _ = query_prom('vm_resources_ram_usage_percent{vm="VM1"}')
                vm2_ram, _ = query_prom('vm_resources_ram_usage_percent{vm="VM2"}')

                recv_m = recv_bps / 1e6
                sent_m = sent_bps / 1e6
                max_recv_m = max(max_recv_m, recv_m)
                max_vm1_cpu = max(max_vm1_cpu, vm1_cpu)

                writer.writerow([
                    f"{elapsed:.1f}", now_str,
                    f"{recv_bps:.2f}", f"{recv_m:.2f}",
                    f"{sent_bps:.2f}", f"{sent_m:.2f}",
                    f"{vm1_cpu:.2f}", f"{vm2_cpu:.2f}",
                    f"{vm1_ram:.2f}", f"{vm2_ram:.2f}"
                ])
                f.flush()
                count += 1

                print(
                    f"[{now_str} | {elapsed:5.1f}s] "
                    f"Recv: {recv_m:6.2f} Mbps | Sent: {sent_m:6.2f} Mbps | "
                    f"VM1 CPU: {vm1_cpu:5.1f}% | VM2 CPU: {vm2_cpu:5.1f}%"
                )

                sleep_left = args.interval - (time.time() - loop_start)
                if sleep_left > 0:
                    time.sleep(sleep_left)

        except KeyboardInterrupt:
            print("\nDa dung thu thap theo yeu cau.")

    print(f"\nHoan tat '{args.name}': {count} mau | Dinh Recv: {max_recv_m:.2f} Mbps | Dinh VM1 CPU: {max_vm1_cpu:.1f}%")

if __name__ == "__main__":
    main()
