import os
import sys
import math
import time
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist

# 1. THAM SO DONG LENH DE DIEU CHINH TAI LINH HOAT
def parse_args():
    parser = argparse.ArgumentParser(description="Huan luyen phan tan PyTorch Data Parallel")
    parser.add_argument("--rank", type=int, required=True, help="0 cho VM1 (Master), 1 cho VM2 (Worker)")
    parser.add_argument("--mode", type=str, default="ramp_slow",
                        choices=["ramp_slow", "ramp_fast", "step", "steady"],
                        help="Kich ban bien thien tai: ramp_slow, ramp_fast, step, steady")
    parser.add_argument("--dim", type=int, default=3500,
                        help="Kich thuoc lop Linear (3500 => ~49 MB gradient moi buoc)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Kich thuoc batch tinh toan (tang len 24-32 neu muon ep CPU cao hon)")
    parser.add_argument("--steps", type=int, default=500,
                        help="Tong so buoc huan luyen (0 = chay vo han)")
    parser.add_argument("--lr", type=float, default=0.5,
                        help="Toc do hoc SGD (an toan, loss giam on dinh)")
    parser.add_argument("--log-every", type=int, default=5,
                        help="In log sau moi N buoc")
    return parser.parse_args()

# 2. TINH THOI GIAN NGHI THEO TUNG KICH BAN TAI
def compute_sleep_time(mode, step):
    if mode == "steady":
        return 0.0
    if mode == "ramp_slow":
        # Giam dan do tre tu 1.2s ve 0.0s trong ~90 buoc de tang tai muot
        return max(0.0, 1.2 * (0.96 ** step) - 0.02)
    if mode == "ramp_fast":
        # Tang tai nhanh hon de thu thap mau doc dung cho LSTM
        return max(0.0, 0.9 * (0.90 ** step) - 0.02)
    if mode == "step":
        # Chu ky bac thang 90 buoc: thap -> trung binh -> cao -> ha tai
        phase = step % 90
        if phase < 20:
            return 1.0
        elif phase < 40:
            return 0.35
        elif phase < 70:
            return 0.0
        else:
            return 0.9
    return 0.0

# 3. HAM HUAN LUYEN PHAN TAN DATA PARALLEL
def run_distributed_training(args):
    rank = args.rank
    world_size = 2
    dim = args.dim
    batch_size = args.batch_size
    num_samples = 128

    # Cau hinh ket noi mang noi bo giua VM1 (ens3) va VM2 (ens2)
    os.environ["MASTER_ADDR"] = "10.0.0.17"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["GLOO_SOCKET_IFNAME"] = "ens3" if rank == 0 else "ens2"

    print(f"[Node {rank}] Dang ket noi nhom PyTorch Distributed (backend=gloo)...")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # Tao quy luat du lieu dich chung (teacher rank-16 de tiet kiem RAM cho VM 2GB)
    torch.manual_seed(42)
    teacher_a = torch.randn(dim, 16) / math.sqrt(dim)
    teacher_b = torch.randn(16, dim) / math.sqrt(16)

    # Moi VM co tap du lieu huan luyen cuc bo rieng (Data Parallel)
    torch.manual_seed(100 + rank)
    x_local = torch.randn(num_samples, dim)
    noise = 0.02 * torch.randn(num_samples, dim)
    y_local = (x_local @ teacher_a) @ teacher_b + noise

    # Khoi tao mo hinh mang no-ron dong bo cung trong so ban dau tren ca 2 VM
    torch.manual_seed(2026)
    model = nn.Linear(dim, dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    total_params = sum(p.numel() for p in model.parameters())
    grad_mb = (total_params * 4) / (1024.0 * 1024.0)
    print(f"[Node {rank}] Ket noi thanh cong! Mode={args.mode} | Params={total_params:,} (~{grad_mb:.1f} MB) | Batch={batch_size}")

    step = 0
    num_batches = num_samples // batch_size
    try:
        while args.steps == 0 or step < args.steps:
            # Lay mini-batch theo chu ky tren du lieu cuc bo
            b_idx = step % num_batches
            start = b_idx * batch_size
            end = start + batch_size
            x_batch = x_local[start:end]
            y_batch = y_local[start:end]

            # Pha 1: Lan truyen thuan + Tinh Loss + Lan truyen nguoc (Tai CPU)
            t_comp_start = time.perf_counter()
            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            comp_ms = (time.perf_counter() - t_comp_start) * 1000.0

            # Pha 2: Dong bo gradient that giua VM1 va VM2 qua OVN/Switch (Tai Mang)
            t_sync_start = time.perf_counter()
            for param in model.parameters():
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                param.grad.data /= world_size
            sync_ms = (time.perf_counter() - t_sync_start) * 1000.0

            # Pha 3: Cap nhat trong so mo hinh
            optimizer.step()

            sleep_s = compute_sleep_time(args.mode, step)
            if step % args.log_every == 0:
                print(
                    f"[Node {rank} | {args.mode}] Step {step:4d} | "
                    f"Loss: {loss.item():.4f} | Compute: {comp_ms:6.1f} ms | "
                    f"Sync: {sync_ms:6.1f} ms | Sleep: {sleep_s:.3f} s",
                    flush=True
                )

            if sleep_s > 0.0:
                time.sleep(sleep_s)
            step += 1

    except KeyboardInterrupt:
        print(f"\n[Node {rank}] Da dung huan luyen tai buoc {step}.")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    run_distributed_training(parse_args())
