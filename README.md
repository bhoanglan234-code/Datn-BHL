# Datn-BHL — Ứng dụng LSTM dự báo và tự động xử lý nghẽn mạng trên OpenStack

Kho lưu trữ mã nguồn, cấu hình hạ tầng, tập dữ liệu và kết quả thực nghiệm của Đồ án Tốt nghiệp: **Ứng dụng LSTM dự báo và tự động xử lý nghẽn mạng trên OpenStack**.

Hệ thống triển khai vòng lặp **AIOps khép kín** theo chiến lược **Train Offline – Predict Online** trên cụm OpenStack đa node (OVN/OVS), kết hợp phân hệ giám sát **Telegraf – Prometheus – Grafana** (chu kỳ 2 giây) và mô hình **LSTM gọn nhẹ** (4.897 tham số) để dự báo sớm lưu lượng mạng (+6 giây) và tự động áp chính sách giới hạn băng thông **Neutron QoS** (`qos_limit_100m`) khi giá trị dự báo vượt ngưỡng cảnh báo vận hành **450 Mbps** (~75% đỉnh tải ứng dụng).

---

## 1. Cấu trúc kho lưu trữ

| Thư mục / Tệp | Nội dung |
| :--- | :--- |
| `src/` | 6 kịch bản chính (`distributed_train_workload.py`, `vm_resource_collector.py`, `collect_multiscenario_data.py`, `train_eval_lstm_baselines.py`, `aiops_closed_loop_v2.py`, `analyze_experiments_v2.py`) và `replot_figures_vi.py` vẽ lại biểu đồ 300 DPI. |
| `configs/openstack/` | Cấu hình DevStack Caracal (`local.conf.controller`, `local.conf.compute`) và hướng dẫn bật phần mở rộng Neutron QoS (`neutron_qos_extension.conf`). |
| `configs/telemetry/` | Cấu hình `telegraf.*.conf`, `vm_resources.*.conf`, `prometheus.yml` (chu kỳ 2 s) và mẫu `grafana_dashboard.json`. |
| `datasets/` | 11 tệp chuỗi thời gian độc lập: 6 Train, 2 Validation, 3 Test (1.050 mẫu, 940 cửa sổ trượt). |
| `models/` | Trọng số tĩnh `lstm_proactive_v2.keras` (4.897 tham số, Best Epoch 59). |
| `results/` | 9 tệp nhật ký đối chứng `exp_*.csv`, `test_predictions_compare.csv`, các báo cáo tổng hợp `.txt` và 7 biểu đồ 300 DPI (`results/figures/`). |

---

## 2. Yêu cầu môi trường & Quy hoạch mạng

* **Hệ điều hành:** Ubuntu Server 22.04 LTS (Python 3.10), kết nối 2 node vật lý qua Switch Gigabit (1 Gbps).
* **Nền tảng:** OpenStack Caracal (`unmaintained/2024.1`, mạng OVN/Geneve UDP 6081), Telegraf, Prometheus, Grafana.

| Thành phần | Vai trò | Giao diện / Hostname | Địa chỉ IP |
| :--- | :--- | :--- | :--- |
| Node 1 (Laptop) | Controller + Compute + Telemetry + AIOps | `controller` (`enp2s0`) | `192.168.1.111` |
| Node 2 (PC) | Compute thuần túy | `compute1` | `192.168.1.108` |
| VM1 (Master) | PyTorch Rank 0 (trên `nova:controller`) | `ens3` (2 vCPU, 2 GB RAM) | `10.0.0.17` |
| VM2 (Worker) | PyTorch Rank 1 (trên `nova:compute1`) | `ens2` (1 vCPU, 2 GB RAM) | `10.0.0.16` |

---

## 3. Hướng dẫn triển khai & Tái lập thực nghiệm

### Bước 1. Dựng cụm OpenStack & Cấu hình QoS
1. Trên cả 2 node, clone DevStack nhánh `unmaintained/2024.1`, sao chép `configs/openstack/local.conf.controller` (Node 1) và `local.conf.compute` (Node 2) vào `~/devstack/local.conf`, thay `YOUR_PASSWORD` bằng mật khẩu quản trị của bạn.
2. Chạy `FORCE=yes ./stack.sh` trên **Node 1 trước**, sau đó chạy trên **Node 2**, rồi đồng bộ host bằng `nova-manage cell_v2 discover_hosts --verbose`.
3. Khởi tạo `VM1` (`nova:controller`) và `VM2` (`nova:compute1`), mở Security Group cho `ICMP`, `TCP 22`, `29500`, `5201` và tạo chính sách QoS hai chiều 100 Mbps (xem chi tiết tại `configs/openstack/neutron_qos_extension.conf`):
```bash
openstack network qos policy create qos_limit_100m
openstack network qos rule create --type bandwidth-limit --max-kbps 100000 --max-burst-kbits 20000 --egress qos_limit_100m
openstack network qos rule create --type bandwidth-limit --max-kbps 100000 --max-burst-kbits 20000 --ingress qos_limit_100m
```

### Bước 2. Cài đặt Telemetry (chu kỳ 2 s) & Kiểm chứng mạng
1. Cài đặt `telegraf` trên cả 2 node, chép `src/vm_resource_collector.py` vào `/usr/local/bin/` (`chmod +x`), áp cấu hình trong `configs/telemetry/` và bật cập nhật RAM thực trên từng host:
```bash
DOM=$(sudo virsh list --name | grep instance- | head -n 1)
sudo virsh dommemstat "$DOM" --period 2 --live
sudo systemctl restart telegraf
```
2. Trên Node 1, cài đặt `prometheus` và `grafana`, áp `configs/telemetry/prometheus.yml` (kiểm tra bằng `promtool check config`), sau đó Import `configs/telemetry/grafana_dashboard.json` trên Grafana (`http://192.168.1.111:3000`).
3. Kiểm chứng đường hầm OVN/Geneve giữa VM1 và VM2 bằng `iperf3 -s -1` (VM1) và `iperf3 -c 10.0.0.17 -t 15` (VM2).

### Bước 3. Cài thư viện, Sinh tải & Huấn luyện LSTM
* Trên **Node 1**: `pip3 install -r requirements.txt`
* Trên **VM1 và VM2**: cài PyTorch bản CPU (`pip3 install torch --index-url https://download.pytorch.org/whl/cpu`) và sao chép `src/distributed_train_workload.py`.

```bash
# Thu thap du lieu da kich ban (Node 1 bat truoc 15s, sau do bat VM1 --rank 0 va VM2 --rank 1)
python3 src/collect_multiscenario_data.py --name train_01_ramp_slow --duration 180
python3 ~/distributed_train_workload.py --rank 0 --mode ramp_slow --steps 260

# Huan luyen ngoai tuyen LSTM (+6s) va doi chieu Persistence, MA-8
python3 src/train_eval_lstm_baselines.py
```

### Bước 4. Chạy đối chứng vòng lặp AIOps & Tái tạo kết quả Chương 4
Nạp quyền OpenStack (hồ sơ `devstack-admin` hoặc `export OS_PASSWORD="YOUR_PASSWORD"`), sau đó chạy lặp `--run-id 1..3` cho 3 chế độ (`no_qos`, `static_qos`, `aiops_lstm`) kết hợp sinh tải `ramp_slow` trên VM1/VM2:
```bash
python3 src/aiops_closed_loop_v2.py --mode aiops_lstm --run-id 1 --duration 140
```
Để tái tạo nhanh toàn bộ bảng thống kê và 7 biểu đồ tiếng Việt 300 DPI từ dữ liệu CSV có sẵn trong `results/` (không cần hạ tầng OpenStack):
```bash
python3 src/replot_figures_vi.py
```

---

## 4. Tóm tắt kết quả thực nghiệm chính

**Đánh giá dự báo +6 giây trên 3 kịch bản kiểm thử độc lập (275 cửa sổ, Zero Data Leakage):**

| Phạm vi | Mô hình | MAE (Mbps) | RMSE (Mbps) | R² | Precision (≥450M) | Recall (≥450M) | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Toàn tập Test | **LSTM (+6 s)** | 73,28 | **112,07** | **0,7792** | 0,820 | **0,901** | 0,858 |
| | Persistence | **69,76** | 132,87 | 0,6896 | **0,865** | 0,865 | **0,865** |
| | Moving Average (MA-8) | 137,65 | 211,44 | 0,2140 | 0,750 | 0,757 | 0,753 |
| Pha có tải (>10 Mbps) | **LSTM (+6 s)** | **73,19** | **116,74** | **0,6462** | 0,820 | **0,901** | 0,858 |
| | Persistence | 83,05 | 144,98 | 0,4545 | **0,865** | 0,865 | **0,865** |
| | Moving Average (MA-8) | 144,95 | 218,64 | -0,2407 | 0,757 | 0,757 | 0,757 |

**Thực nghiệm đối chứng vòng lặp khép kín (`ramp_slow`, 3 lần chạy/chế độ):**

| Chế độ | Đỉnh lưu lượng (Mbps) | TB pha có tải (Mbps) | Thời gian >450 Mbps (s) | Sau ổn định QoS (Mbps) |
| :--- | :---: | :---: | :---: | :---: |
| `no_qos` | 535,3 ± 53,5 | 382,9 ± 15,3 | 29,3 ± 5,0 | 382,9 ± 15,3 |
| `static_qos` | 110,1 ± 6,1 | 93,2 ± 1,7 | 0,0 ± 0,0 | 93,2 ± 1,7 |
| **`aiops_lstm`** | **344,1 ± 16,5** | **145,2 ± 12,4** | **0,0 ± 0,0** | **104,0 ± 1,9** |

* Độ trễ trung bình ở chế độ `aiops_lstm`: suy luận LSTM **26,04 ms**, độ trễ thực thi Neutron API (*Action Latency*) **0,80 s** (0,41–1,25 s), độ trễ hội tụ quan sát (*Observation Latency* qua cửa sổ `rate[10s]`) **12,59 s**.

---

## 5. Bảo mật

Mật khẩu quản trị trong các tệp cấu hình và mã nguồn đã được thay thế bằng `YOUR_PASSWORD` hoặc đọc qua biến môi trường `OS_PASSWORD`. Không lưu trữ `clouds.yaml`, `openrc` hoặc khóa SSH trong kho lưu trữ này.
