import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import csv
import time
import argparse
from datetime import datetime
import requests
import numpy as np
import openstack
from tensorflow.keras.models import load_model

# 1. CAU HINH HE THONG DONG BO VOI MODEL V2
PROMETHEUS_URL = "http://localhost:9090/api/v1/query"
MODEL_PATH = "/home/stack/devstack/lstm_proactive_v2.keras"
OUT_DIR = "/home/stack/devstack/experiments"

THRESHOLD_BPS = 450_000_000.0     # Nguong canh bao nghen som: 450 Mbps
MAX_SCALE_BPS = 700_000_000.0     # Thang chuan hoa co dinh [0, 700] Mbps
SAFE_SETTLED_BPS = 120_000_000.0  # Nguong xac nhan da ha tai on dinh: 120 Mbps
WINDOW_SIZE = 8                   # 8 mau (16 giay)
SAMPLE_INTERVAL = 2.0             # Chu ky 2 giay/lan
QOS_POLICY_NAME = "qos_limit_100m"
TARGET_VM_NAME = "VM1"

def parse_args():
    parser = argparse.ArgumentParser(description="Thuc nghiem doi chung 3 kich ban AIOps")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["no_qos", "static_qos", "aiops_lstm"],
                        help="Che do: no_qos | static_qos | aiops_lstm")
    parser.add_argument("--run-id", type=int, default=1,
                        help="So thu tu lan chay lap (vd: 1, 2, 3)")
    parser.add_argument("--duration", type=int, default=150,
                        help="Thoi gian giam sat tinh bang giay (mac dinh 150s)")
    return parser.parse_args()

# 2. KET NOI OPENSTACK & THAO TAC QOS TREN PORT VM1
def get_openstack_conn():
    try:
        return openstack.connect(cloud="devstack-admin")
    except Exception:
        return openstack.connect(
            auth_url="http://192.168.1.111/identity",
            project_name="admin",
            username="admin",
            password=os.environ.get("OS_PASSWORD", "YOUR_PASSWORD"),
            region_name="RegionOne",
            user_domain_name="Default",
            project_domain_name="Default"
        )

def set_vm_qos(conn, enable_qos):
    t0 = time.perf_counter()
    server = conn.compute.find_server(TARGET_VM_NAME)
    if not server:
        raise RuntimeError(f"Khong tim thay may ao {TARGET_VM_NAME}")
    ports = list(conn.network.ports(device_id=server.id))
    if not ports:
        raise RuntimeError(f"Khong tim thay port mang cua {TARGET_VM_NAME}")

    if enable_qos:
        policy = conn.network.find_qos_policy(QOS_POLICY_NAME)
        if not policy:
            raise RuntimeError(f"Khong tim thay chinh sach QoS {QOS_POLICY_NAME}")
        for p in ports:
            conn.network.update_port(p.id, qos_policy_id=policy.id)
        lat = time.perf_counter() - t0
        return ports[0].id, lat
    else:
        for p in ports:
            conn.network.update_port(p.id, qos_policy_id=None)
        lat = time.perf_counter() - t0
        return ports[0].id, lat

# 3. TRUY VAN METRICS TU PROMETHEUS
def query_prom(promql, fallback=None):
    try:
        r = requests.get(PROMETHEUS_URL, params={"query": promql}, timeout=2)
        res = r.json().get("data", {}).get("result", [])
        if res:
            return float(res[0]["value"][1]), True
        if fallback:
            r2 = requests.get(PROMETHEUS_URL, params={"query": fallback}, timeout=2)
            res2 = r2.json().get("data", {}).get("result", [])
            if res2:
                return float(res2[0]["value"][1]), True
        return 0.0, True
    except requests.exceptions.RequestException:
        return 0.0, False

def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, f"exp_{args.mode}_run{args.run_id}.csv")

    print("Dang ket noi OpenStack SDK va thiet lap trang thai ban dau...")
    conn = get_openstack_conn()
    if args.mode == "static_qos":
        port_id, init_lat = set_vm_qos(conn, enable_qos=True)
        print(f"[STATIC_QOS] Da ap dat san {QOS_POLICY_NAME} vao Port {port_id} ({init_lat:.2f}s)")
    else:
        port_id, init_lat = set_vm_qos(conn, enable_qos=False)
        print(f"[{args.mode.upper()}] Da dam bao go QoS khoi Port {port_id} ({init_lat:.2f}s)")

    print(f"Dang nap mo hinh AI: {MODEL_PATH}...")
    model = load_model(MODEL_PATH, compile=False)
    print("Nap mo hinh thanh cong!\n")

    q_recv = 'rate(net_bytes_recv{host="controller",interface=~"enp.*"}[10s]) * 8'
    q_recv_fb = 'rate(net_bytes_recv{interface=~"enp.*"}[10s]) * 8'
    q_sent = 'rate(net_bytes_sent{host="controller",interface=~"enp.*"}[10s]) * 8'

    init_bps, ok = query_prom(q_recv, q_recv_fb)
    if not ok:
        print("[CANH BAO] Khong ket noi duoc Prometheus cong 9090!")
    history = [init_bps] * WINDOW_SIZE

    qos_applied = (args.mode == "static_qos")
    stabilized = False

    t_exp_start = time.time()
    t_load_start = None
    t_trigger = None
    t_api_done = None
    t_stabilized = None
    api_latency_recorded = 0.0

    print(f"Bat dau ghi log thuc nghiem tai: {csv_path}")
    print(f"Che do: {args.mode} | Lan chay: #{args.run_id} | Thoi luong: {args.duration}s\n")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "elapsed_s", "timestamp", "mode", "run_id",
            "current_mbps", "sent_mbps", "predicted_mbps",
            "inference_ms", "vm1_cpu_pct", "vm2_cpu_pct",
            "vm1_ram_pct", "vm2_ram_pct", "event", "api_latency_s"
        ])

        try:
            while True:
                loop_t0 = time.time()
                elapsed = loop_t0 - t_exp_start
                if args.duration > 0 and elapsed > args.duration:
                    break

                now_str = datetime.now().strftime("%H:%M:%S")
                cur_bps, ok = query_prom(q_recv, q_recv_fb)
                if not ok:
                    print(f"[{now_str}] [LOI] Mat ket noi Prometheus...")
                    time.sleep(SAMPLE_INTERVAL)
                    continue

                sent_bps, _ = query_prom(q_sent)
                vm1_cpu, _ = query_prom('vm_resources_cpu_usage_percent{vm="VM1"}')
                vm2_cpu, _ = query_prom('vm_resources_cpu_usage_percent{vm="VM2"}')
                vm1_ram, _ = query_prom('vm_resources_ram_usage_percent{vm="VM1"}')
                vm2_ram, _ = query_prom('vm_resources_ram_usage_percent{vm="VM2"}')

                history.append(cur_bps)
                history.pop(0)

                scaled = np.clip(np.array(history, dtype=np.float32) / MAX_SCALE_BPS, 0.0, 1.0)
                X_in = scaled.reshape(1, WINDOW_SIZE, 1)

                t_inf0 = time.perf_counter()
                pred_scaled = float(model(X_in, training=False).numpy()[0][0])
                infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                pred_bps = max(0.0, pred_scaled * MAX_SCALE_BPS)

                cur_m = cur_bps / 1e6
                sent_m = sent_bps / 1e6
                pred_m = pred_bps / 1e6

                event_str = "MONITOR"
                step_api_lat = 0.0

                if t_load_start is None and cur_m >= 20.0:
                    t_load_start = loop_t0
                    event_str = "LOAD_STARTED"

                print(
                    f"[{now_str} | {elapsed:5.1f}s] Cur: {cur_m:6.2f} Mbps | "
                    f"AI(+6s): {pred_m:6.2f} Mbps | Inf: {infer_ms:4.1f}ms | "
                    f"VM1_CPU: {vm1_cpu:5.1f}% | VM2_CPU: {vm2_cpu:5.1f}%"
                )

                # Kich hoat QoS chu dong khi chay che do aiops_lstm
                if args.mode == "aiops_lstm" and not qos_applied and pred_bps > THRESHOLD_BPS:
                    t_trigger = time.time()
                    print("\n================================================================")
                    print(f">>> [TIMELINE T_trigger = {t_trigger - t_exp_start:.2f}s] AI DU BAO {pred_m:.2f} Mbps > 450 Mbps!")
                    try:
                        _, step_api_lat = set_vm_qos(conn, enable_qos=True)
                        t_api_done = time.time()
                        api_latency_recorded = step_api_lat
                        qos_applied = True
                        event_str = "QOS_APPLIED"
                        print(f">>> [TIMELINE T_api_done = {t_api_done - t_exp_start:.2f}s] Neutron API thuc thi mat {step_api_lat:.2f}s")
                    except Exception as e:
                        print(f"[LOI NEUTRON API]: {e}")
                    print("================================================================\n")

                # Xac nhan he thong da ha tai va on dinh sau khi ap QoS
                elif args.mode == "aiops_lstm" and qos_applied and not stabilized and cur_bps <= SAFE_SETTLED_BPS:
                    t_stabilized = time.time()
                    stabilized = True
                    e2e_sec = t_stabilized - t_trigger
                    event_str = f"STABILIZED_{e2e_sec:.2f}s"
                    print(f"\n>>> [TIMELINE T_stabilized = {t_stabilized - t_exp_start:.2f}s] Ha ve {cur_m:.2f} Mbps (End-to-End: {e2e_sec:.2f}s)\n")

                writer.writerow([
                    f"{elapsed:.2f}", now_str, args.mode, args.run_id,
                    f"{cur_m:.2f}", f"{sent_m:.2f}", f"{pred_m:.2f}",
                    f"{infer_ms:.2f}", f"{vm1_cpu:.2f}", f"{vm2_cpu:.2f}",
                    f"{vm1_ram:.2f}", f"{vm2_ram:.2f}", event_str, f"{step_api_lat:.2f}"
                ])
                f.flush()

                sleep_left = SAMPLE_INTERVAL - (time.time() - loop_t0)
                if sleep_left > 0:
                    time.sleep(sleep_left)

        except KeyboardInterrupt:
            print("\nDa dung thuc nghiem theo yeu cau.")

    print("\n---------------- TOM TAT MOC TIMELINE PHIEN CHAY ----------------")
    if t_load_start:
        print(f"T_load_start : {t_load_start - t_exp_start:6.2f}s (Bat dau tang tai > 20 Mbps)")
    if t_trigger:
        print(f"T_trigger    : {t_trigger - t_exp_start:6.2f}s (AI du bao +6s vuot 450 Mbps)")
    if t_api_done:
        print(f"T_api_done   : {t_api_done - t_exp_start:6.2f}s (Do tre Neutron API: {api_latency_recorded:.2f}s)")
    if t_stabilized and t_trigger:
        print(f"T_stabilized : {t_stabilized - t_exp_start:6.2f}s (Tong do tre End-to-End: {t_stabilized - t_trigger:.2f}s)")
    print(f"File log CSV : {csv_path}")
    print("-----------------------------------------------------------------")

if __name__ == "__main__":
    main()
