# Datn-BHL — Ứng dụng LSTM dự báo và tự động xử lý nghẽn mạng trên OpenStack

Kho lưu trữ chính thức chứa toàn bộ mã nguồn, tệp cấu hình hạ tầng OpenStack – Telemetry, bộ dữ liệu thực nghiệm đa kịch bản, mô hình LSTM đã huấn luyện và kết quả đối chứng của Đồ án Tốt nghiệp: **Ứng dụng mô hình học sâu LSTM dự báo và tự động xử lý nghẽn mạng (AIOps) trên nền tảng điện toán đám mây OpenStack**.

---

## 1. Tổng quan kiến trúc & Kết quả nổi bật

Hệ thống được thiết kế theo **kiến trúc 4 tầng** vận hành khép kín theo chiến lược **Train Offline – Predict Online**:

1. **Tầng Hạ tầng vật lý:** 02 máy chủ Ubuntu Server 22.04 LTS kết nối qua Switch Gigabit (1 Gbps).
2. **Tầng Đám mây OpenStack:** Cụm OpenStack Caracal (`unmaintained/2024.1`) đa node sử dụng mạng định nghĩa bằng phần mềm **OVN/OVS** (đóng gói đường hầm Geneve, UDP 6081) và phần mở rộng **Neutron QoS**.
3. **Tầng Giám sát Telemetry:** Chuỗi **Telegraf → Prometheus → Grafana** thu thập đồng bộ theo chu kỳ **2 giây** cả thông lượng mạng card vật lý (`rate(net_bytes_recv[10s]) * 8`) lẫn tài nguyên CPU/RAM thực của từng máy ảo qua `vm_resource_collector.py`.
4. **Tầng AI & Tự động hóa (AIOps):** Mô hình **LSTM gọn nhẹ (4.897 tham số)** sử dụng cửa sổ trượt $k = 8$ mẫu (16 s) dự báo sớm $H = 3$ bước (**+6 giây**). Khi lưu lượng dự báo vượt ngưỡng **450 Mbps**, tác nhân tự động gọi OpenStack Neutron API gắn chính sách `qos_limit_100m` (100 Mbps hai chiều) lên cổng mạng của VM1.

### Tóm tắt kết quả thực nghiệm (Chương 4)

* **Đánh giá mô hình LSTM (+6 s) trên 3 kịch bản kiểm thử độc lập (275 cửa sổ, Zero Data Leakage):**

| Phạm vi đánh giá | Mô hình | MAE (Mbps) | RMSE (Mbps) | $R^2$ | Precision ($\ge$450M) | Recall ($\ge$450M) | F1-score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Toàn tập Test** (275 cửa sổ) | **LSTM (+6 s)** | 73,28 | **112,07** | **0,7792** | 0,820 | **0,901** | 0,858 |
| | Persistence (Baseline) | **69,76** | 132,87 | 0,6896 | **0,865** | 0,865 | **0,865** |
| | Moving Average (MA-8) | 137,65 | 211,44 | 0,2140 | 0,750 | 0,757 | 0,753 |
| **Pha có tải (> 10 Mbps)** | **LSTM (+6 s)** | **73,19** | **116,74** | **0,6462** | 0,820 | **0,901** | 0,858 |
| | Persistence (Baseline) | 83,05 | 144,98 | 0,4545 | **0,865** | 0,865 | **0,865** |
| | Moving Average (MA-8) | 144,95 | 218,64 | -0,2407 | 0,757 | 0,757 | 0,757 |

* **Thực nghiệm đối chứng vòng lặp khép kín (3 chế độ × 3 lần lặp = 9 phiên):**

| Chế độ vận hành | Đỉnh lưu lượng (Mbps) | TB pha có tải (Mbps) | Thời gian > 450 Mbps (s) | Mức ổn định sau QoS (Mbps) |
| :--- | :---: | :---: | :---: | :---: |
| `no_qos` (Không QoS) | 535,3 ± 53,5 | 382,9 ± 15,3 | 29,3 ± 5,0 | 382,9 ± 15,3 |
| `static_qos` (QoS cố định 100 Mbps) | 110,1 ± 6,1 | 93,2 ± 1,7 | 0,0 ± 0,0 | 93,2 ± 1,7 |
| **`aiops_lstm` (LSTM + QoS tự động)** | **344,1 ± 16,5** | **145,2 ± 12,4** | **0,0 ± 0,0** | **104,0 ± 1,9** |

* Độ trễ trung bình chế độ `aiops_lstm`: suy luận LSTM **26,04 ms**, thực thi Neutron API **0,80 s** (nhanh nhất 0,41 s), tổng thời gian hội tụ End-to-End **12,59 s** (bao gồm cửa sổ làm mịn `rate[10s]`).

---

## 2. Cấu trúc kho lưu trữ

```text
Datn-BHL/
├── README.md                                   # Tài liệu hướng dẫn triển khai và tái lập thực nghiệm
├── requirements.txt                            # Danh sách thư viện Python cho Controller Node
├── .gitignore                                  # Quy tắc loại trừ thông tin xác thực và tệp tạm
├── src/
│   ├── distributed_train_workload.py           # Sinh tải huấn luyện phân tán PyTorch Data Parallel (VM1, VM2)
│   ├── vm_resource_collector.py                # Thu thập CPU/RAM thực của VM qua KVM/QEMU & virsh dommemstat
│   ├── collect_multiscenario_data.py           # Thu thập chuỗi thời gian đa kịch bản từ Prometheus API (chu kỳ 2 s)
│   ├── train_eval_lstm_baselines.py            # Huấn luyện LSTM (+6 s) và đối chiếu Persistence, MA-8 (Zero Leakage)
│   ├── aiops_closed_loop_v2.py                 # Tác nhân AIOps trực tuyến chạy 3 chế độ đối chứng & gọi Neutron API
│   ├── analyze_experiments_v2.py               # Tổng hợp thống kê lặp lại 3 lần cho 3 chế độ đối chứng
│   └── replot_figures_vi.py                    # Tái tạo trọn bộ 7 biểu đồ tiếng Việt độ phân giải 300 DPI
├── configs/
│   ├── openstack/
│   │   ├── local.conf.controller               # Cấu hình DevStack Node 1 (Controller + Compute, đã ẩn mật khẩu)
│   │   ├── local.conf.compute                  # Cấu hình DevStack Node 2 (Compute1, đã ẩn mật khẩu)
│   │   └── neutron_qos_extension.conf          # Hướng dẫn bật phần mở rộng Neutron QoS và tạo qos_limit_100m
│   └── telemetry/
│       ├── telegraf.controller.conf            # Cấu hình Telegraf Agent Node 1 (chu kỳ 2 s, cổng :9273)
│       ├── telegraf.compute.conf               # Cấu hình Telegraf Agent Node 2 (chu kỳ 2 s, cổng :9273)
│       ├── vm_resources.controller.conf        # Plugin inputs.exec giám sát CPU/RAM của VM1
│       ├── vm_resources.compute.conf           # Plugin inputs.exec giám sát CPU/RAM của VM2
│       ├── prometheus.yml                      # Cấu hình Prometheus scrape đồng bộ 2 s
│       └── grafana_dashboard.json              # Mẫu Dashboard Grafana (Network Throughput, VM CPU, VM RAM)
├── datasets/                                   # 11 tệp chuỗi thời gian độc lập (1.050 mẫu, 940 cửa sổ)
│   ├── train_01_ramp_slow.csv
│   ├── train_02_ramp_fast.csv
│   ├── train_03_step.csv
│   ├── train_04_steady_burst.csv
│   ├── train_05_ramp_heavy.csv
│   ├── train_06_short_spikes.csv
│   ├── val_01_step.csv
│   ├── val_02_ramp_fast.csv
│   ├── test_01_ramp_unseen.csv
│   ├── test_02_step_unseen.csv
│   └── test_03_burst_ramp.csv
├── models/
│   └── lstm_proactive_v2.keras                 # Trọng số tĩnh mô hình LSTM (4.897 tham số, Best Epoch 59)
└── results/
    ├── exp_no_qos_run{1..3}.csv                # 3 phiên đối chứng không QoS
    ├── exp_static_qos_run{1..3}.csv            # 3 phiên đối chứng QoS cố định 100 Mbps
    ├── exp_aiops_lstm_run{1..3}.csv            # 3 phiên đối chứng AIOps LSTM chủ động
    ├── test_predictions_compare.csv            # Bảng dự báo đối chiếu 275 cửa sổ Test
    ├── model_comparison_report.txt             # Báo cáo đánh giá LSTM vs. Persistence vs. MA-8
    ├── experiments_summary_report.txt          # Báo cáo thống kê 9 phiên đối chứng
    └── figures/                                # 7 biểu đồ đánh giá độ phân giải 300 DPI
        ├── fig1_3scenarios_comparison_vi.png
        ├── fig2_aiops_timeline_run1_vi.png
        ├── fig2_aiops_timeline_run2_vi.png
        ├── fig2_aiops_timeline_run3_vi.png
        ├── fig3_model_test_01_ramp_unseen_vi.png
        ├── fig3_model_test_02_step_unseen_vi.png
        └── fig3_model_test_03_burst_ramp_vi.png
```

---

## 3. Yêu cầu môi trường & Quy hoạch mạng

* **Hệ điều hành:** Ubuntu Server 22.04 LTS (Python 3.10.12), tài khoản vận hành `stack` có quyền `sudo` không mật khẩu.
* **Kết nối vật lý:** Switch Gigabit Ethernet (1000 Mbps) nối trực tiếp Node 1 và Node 2.

| Thành phần | Vai trò | Hostname / Giao diện | Địa chỉ IP | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| **Node 1 (Laptop)** | Controller + Compute + Telemetry + AIOps | `controller` (`enp2s0`) | `192.168.1.111` | Chạy OpenStack Core, Prometheus (:9090), Grafana (:3000), Telegraf (:9273) |
| **Node 2 (PC)** | Compute thuần túy | `compute1` | `192.168.1.108` | Chạy `n-cpu`, `ovn-controller`, Telegraf (:9273) |
| **VM1 (Master)** | PyTorch Rank 0 (trên Node 1) | `ens3` | `10.0.0.17` | 2 vCPU, 2048 MB RAM, cổng TCP 29500 (Gloo Master) |
| **VM2 (Worker)** | PyTorch Rank 1 (trên Node 2) | `ens2` | `10.0.0.16` | 1 vCPU, 2048 MB RAM, kết nối qua đường hầm OVN/Geneve |

---

## 4. Hướng dẫn dựng cụm OpenStack (DevStack Caracal)

### 4.1. Triển khai Node 1 (Controller) và Node 2 (Compute)

1. Trên **cả 2 node**, clone DevStack nhánh `unmaintained/2024.1`:
```bash
git clone https://opendev.org/openstack/devstack ~/devstack
cd ~/devstack
git checkout -B unmaintained/2024.1 origin/unmaintained/2024.1
```
2. Sao chép tệp cấu hình tương ứng và **thay `YOUR_PASSWORD` bằng mật khẩu quản trị của bạn**:
   * Trên **Node 1 (`controller`)**: copy `configs/openstack/local.conf.controller` → `~/devstack/local.conf`
   * Trên **Node 2 (`compute1`)**: copy `configs/openstack/local.conf.compute` → `~/devstack/local.conf`
3. Chạy `FORCE=yes ./stack.sh` trên **Node 1 trước**, đợi hoàn tất rồi mới chạy `FORCE=yes ./stack.sh` trên **Node 2**.
4. Trên **Node 1**, đồng bộ danh sách hypervisor:
```bash
cd ~/devstack && source openrc admin admin
nova-manage cell_v2 discover_hosts --verbose
openstack compute service list
```

### 4.2. Mở Security Group, khởi tạo VM1/VM2 và tạo chính sách QoS

```bash
cd ~/devstack && source openrc admin admin

# Mo cac cong ICMP, SSH (22), PyTorch Gloo (29500) va iperf3 (5201)
for sg in $(openstack security group list -f value -c ID); do
    openstack security group rule create --proto icmp "$sg" 2>/dev/null || true
    openstack security group rule create --proto tcp --dst-port 22 "$sg" 2>/dev/null || true
    openstack security group rule create --proto tcp --dst-port 29500 "$sg" 2>/dev/null || true
    openstack security group rule create --proto tcp --dst-port 5201 "$sg" 2>/dev/null || true
done

# Kich hoat Neutron QoS (neu chua bat q-qos trong local.conf, xem configs/openstack/neutron_qos_extension.conf)
# Tao chinh sach gioi han bang thong 2 chieu 100 Mbps (burst 20 Mbits)
openstack network qos policy create qos_limit_100m
openstack network qos rule create --type bandwidth-limit --max-kbps 100000 --max-burst-kbits 20000 --egress qos_limit_100m
openstack network qos rule create --type bandwidth-limit --max-kbps 100000 --max-burst-kbits 20000 --ingress qos_limit_100m
```
* Khởi tạo `VM1` trên `--availability-zone nova:controller` và `VM2` trên `--availability-zone nova:compute1` cùng mạng nội bộ `10.0.0.0/26` (kèm `--config-drive true` nếu cấp mật khẩu qua `--user-data`).

---

## 5. Hướng dẫn cài đặt Telemetry (chu kỳ 2 s) & kiểm chứng mạng

1. **Cài đặt Telegraf trên cả 2 node** và triển khai `vm_resource_collector.py`:
```bash
sudo apt update && sudo apt install -y telegraf
sudo cp src/vm_resource_collector.py /usr/local/bin/vm_resource_collector.py
sudo chmod +x /usr/local/bin/vm_resource_collector.py

# Node 1 (controller):
sudo cp configs/telemetry/telegraf.controller.conf /etc/telegraf/telegraf.conf
sudo cp configs/telemetry/vm_resources.controller.conf /etc/telegraf/telegraf.d/vm_resources.conf

# Node 2 (compute1):
# sudo cp configs/telemetry/telegraf.compute.conf /etc/telegraf/telegraf.conf
# sudo cp configs/telemetry/vm_resources.compute.conf /etc/telegraf/telegraf.d/vm_resources.conf

# Bat chu ky cap nhat RAM thuc (virtio-balloon) 2s tren moi host dang chay VM:
DOM=$(sudo virsh list --name | grep instance- | head -n 1)
sudo virsh dommemstat "$DOM" --period 2 --live
sudo systemctl restart telegraf
```

2. **Cài đặt Prometheus & Grafana trên Node 1 (`controller`):**
```bash
sudo apt install -y prometheus
sudo cp configs/telemetry/prometheus.yml /etc/prometheus/prometheus.yml
promtool check config /etc/prometheus/prometheus.yml
sudo systemctl restart prometheus
```
   * Mở Grafana tại `http://192.168.1.111:3000`, thêm Data Source Prometheus (`http://localhost:9090`), sau đó **Import** tệp `configs/telemetry/grafana_dashboard.json`.

3. **Kiểm chứng đường hầm OVN/Geneve (VM1 ↔ VM2):**
   * Trên **VM1**: `iperf3 -s -1`
   * Trên **VM2**: `iperf3 -c 10.0.0.17 -t 15` và `ping -c 30 -i 0.2 10.0.0.17`

---

## 6. Quy trình chạy thực nghiệm & Tái tạo kết quả Chương 4

### 6.1. Cài đặt thư viện Python

* Trên **Node 1 (`controller`)**: `pip3 install -r requirements.txt`
* Trên **VM1 và VM2**: cài PyTorch CPU (`pip3 install torch --index-url https://download.pytorch.org/whl/cpu`) và sao chép `src/distributed_train_workload.py` vào `~/`.

### 6.2. Chạy sinh tải & Thu thập dữ liệu đa kịch bản

```bash
# Tren Node 1 (Controller): bat thu thap truoc 15 giay
python3 src/collect_multiscenario_data.py --name train_01_ramp_slow --duration 180

# Tren VM1 (Master - Rank 0):
python3 ~/distributed_train_workload.py --rank 0 --mode ramp_slow --steps 260

# Tren VM2 (Worker - Rank 1):
python3 ~/distributed_train_workload.py --rank 1 --mode ramp_slow --steps 260
```

### 6.3. Huấn luyện ngoại tuyến LSTM & Đối chiếu Baseline

```bash
python3 src/train_eval_lstm_baselines.py
```
Kết quả sinh ra `models/lstm_proactive_v2.keras`, `results/model_comparison_report.txt` và `results/test_predictions_compare.csv`.

### 6.4. Chạy 9 phiên đối chứng vòng lặp AIOps

Đảm bảo biến môi trường xác thực OpenStack đã nạp (`source ~/devstack/openrc admin admin` hoặc hồ sơ `devstack-admin` trong `/etc/openstack/clouds.yaml`, hoặc xuất biến `export OS_PASSWORD="YOUR_PASSWORD"`). Chạy lặp lại `--run-id` từ `1` đến `3` cho từng chế độ:

```bash
# Che do 1: Khong QoS
python3 src/aiops_closed_loop_v2.py --mode no_qos --run-id 1 --duration 140

# Che do 2: QoS co dinh 100 Mbps
python3 src/aiops_closed_loop_v2.py --mode static_qos --run-id 1 --duration 140

# Che do 3: LSTM du bao som (+6s) + Neutron QoS tu dong
python3 src/aiops_closed_loop_v2.py --mode aiops_lstm --run-id 1 --duration 140
```
*(Khởi chạy song song `distributed_train_workload.py --mode ramp_slow --steps 130` trên VM1 và VM2 sau khi bật tác nhân AIOps 15 giây.)*

### 6.5. Tái tạo bảng tổng hợp & Toàn bộ biểu đồ 300 DPI

Bạn có thể chạy trực tiếp lệnh dưới đây ngay trên máy cá nhân (không cần hạ tầng OpenStack) để tái tạo toàn bộ 7 biểu đồ tiếng Việt 300 DPI từ các tệp CSV có sẵn trong `results/`:

```bash
python3 src/replot_figures_vi.py
```

---

## 7. Lưu ý bảo mật

* Toàn bộ mật khẩu thật trong `configs/openstack/local.conf.*` và `src/aiops_closed_loop_v2.py` đã được ẩn bằng chuỗi mẫu `YOUR_PASSWORD` hoặc đọc qua biến môi trường `OS_PASSWORD` / hồ sơ `devstack-admin`.
* Không lưu trữ `clouds.yaml`, `openrc` hoặc khóa SSH riêng tư trong kho lưu trữ này.
