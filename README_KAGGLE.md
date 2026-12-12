# SNS-QuanTA Benchmark Suite — Kaggle GPU Execution Guide

Codebase chuẩn hóa cho **SNS-QuanTA (Spectral Input Null-Space Quantum-Informed Tensor Adaptation)** trên hai hệ kiến trúc **CLIP ViT-B/16 (MTIL 11 tasks)** và **LLaVA-1.5-7B (MLLM-DCL & UCIT)**, tối ưu sẵn để chạy trực tiếp trên **Kaggle GPU (T4, P100, T4x2, L4/A100)** mà không bị OOM hay mất tiến trình khi hết 12 giờ.

---

## 1. Các tính năng chống lỗi môi trường & chống OOM trên Kaggle
- **Tự động nhận diện GPU & Precision (`src/utils/hardware.py`):**
  - `T4` / `P100` / `V100` → tự động bật `FP16 + GradScaler` (các gate tensor QuanTA giữ `FP32` nên không bao giờ lỗi unscale hay underflow).
  - `L4` / `A100` / `H100` → tự động bật `BF16` không cần GradScaler.
- **Zero-Drift & Zero-OOM Memory Layout:**
  - `W_master` và `C_cum` lưu hoàn toàn ở `FP32` trên **CPU RAM** (tránh trôi số học `FP16/BF16` và giải phóng toàn bộ GPU VRAM cho activation).
  - `q_proj`/`k_proj`/`v_proj` dùng chung `shared_input_group`, giảm 50%–67% RAM và VRAM bộ nhớ phổ.
  - Hỗ trợ `device_map="auto"` + `gradient_checkpointing` cho **LLaVA-1.5-7B trên Kaggle T4x2 (2×16GB)**.
- **Auto-Resume chống Timeout 12 giờ (`src/engine/checkpoint.py`):**
  - Sau mỗi task, lưu nguyên tử `cl_state_latest.pt` (gồm `W_master` FP32, `C_cum` FP32, ma trận $T \times T$ và log). Khi phiên Kaggle bị ngắt, chỉ cần gắn output phiên cũ vào Input (hoặc chạy lại đúng thư mục) — script sẽ tự động bỏ qua các task đã hoàn thành và chạy tiếp từ task kế tiếp!

---

## 2. Hướng dẫn Upload & Chạy trên Kaggle (Từng Bước)

### Bước 1: Đóng gói & Upload Code
**Cách A (Khuyên dùng — Push GitHub):**
1. Push thư mục `sns_quanta_benchmark/` lên GitHub repository của bạn.
2. Trong Notebook Kaggle, clone về `/kaggle/working/`:
   ```bash
   !git clone https://github.com/<your-user>/<your-repo>.git /kaggle/working/sns_quanta_benchmark
   ```
**Cách B (Upload Kaggle Dataset):**
1. Nén thư mục `sns_quanta_benchmark/` thành `sns_quanta_benchmark.zip`.
2. Trên Kaggle → **Datasets** → **New Dataset** → upload file zip với tên `sns-quanta-benchmark`.
3. Trong Notebook Kaggle → **Add Input** → thêm dataset `sns-quanta-benchmark` (sẽ nằm tại `/kaggle/input/sns-quanta-benchmark`).

### Bước 2: Chuẩn bị Dữ liệu (Datasets)
- **CLIP / MTIL (11 tasks):**
  - Đa số tập dữ liệu (`Aircraft`, `CIFAR100`, `DTD`, `EuroSAT`, `Flowers`, `Food`, `MNIST`, `OxfordPet`, `Caltech101`, `SUN397`) hỗ trợ **tự động tải** qua `torchvision` nếu bật Internet trên Kaggle.
  - Riêng `StanfordCars` (hoặc để tiết kiệm thời gian tải lại giữa các phiên), bạn nên gắn Kaggle Dataset công khai (vd. `stanford-cars-dataset`) hoặc upload thư mục có cấu trúc `train/<class>/*.jpg` và `test/<class>/*.jpg` vào `/kaggle/input/`. Loader `src/data/mtil_datasets.py` sẽ **tự động phát hiện** `/kaggle/input/<slug>` trước khi tải!
- **LLaVA-1.5-7B (MLLM-DCL / UCIT):**
  - Chuẩn bị các file annotation `.json` hoặc `.jsonl` (hỗ trợ cả định dạng LLaVA `conversations` lẫn định dạng phẳng `{"image": "...", "question": "...", "answer": "..."}`) kèm thư mục ảnh, upload thành Kaggle Dataset và cập nhật đường dẫn trong `configs/llava_mcl.yaml`.

### Bước 3: Chọn Accelerator & Chạy Notebook
1. Mở `notebooks/kaggle_clip_mtil.ipynb` (chọn **GPU T4 x1** hoặc **P100** hoặc **T4 x2**, bật **Internet**).
2. Hoặc mở `notebooks/kaggle_llava_mcl.ipynb` (bắt buộc chọn **GPU T4 x2** để đủ 32GB VRAM cho LLaVA-1.5-7B).
3. Bấm **Run All**! Notebook sẽ tuần tự:
   - Cài đặt `requirements_kaggle.txt`
   - Chạy kiểm thử đơn vị (`pytest`) xác nhận toán học chuẩn xác 100%
   - Chạy **Phase 0 Sanity Check** (so sánh `LoRA` vs `Vanilla QuanTA` vs `SNS-QuanTA`)
   - Chạy **Phase 1 Full Continual Learning** (có tự động lưu & Auto-Resume)
   - Xuất kết quả tự động ra `outputs/.../*.csv`, `*.json`, và `*.md`!

---

## 3. Chạy nhanh qua CLI (Local hoặc Kaggle Terminal)

```bash
cd sns_quanta_benchmark

# 1. Chạy toàn bộ Unit Tests & Smoke Tests
pytest -v tests/

# 2. Phase 0 Go/No-Go Sanity Check (CLIP trên Aircraft/DTD hoặc chế độ --synthetic)
python scripts/run_phase0_sanity.py --config configs/clip_mtil.yaml --tasks Aircraft DTD --epochs 3

# 3. Full CLIP ViT-B/16 trên MTIL (Order-I)
python scripts/run_clip_mtil.py --config configs/clip_mtil.yaml --method sns_quanta --order order1

# 4. Full LLaVA-1.5-7B trên MLLM-DCL (tối ưu T4x2)
python scripts/run_llava_mcl.py --config configs/llava_mcl.yaml --benchmark mllm_dcl --method sns_quanta
```

---

## 4. Chạy Offline trên Kaggle RTX PRO 6000 (96 GB VRAM, Internet OFF)

1. **Đóng gói Weights & Wheels 1 lần (CPU + Internet ON):**
   - Upload/mở `notebooks/kaggle_pack_llava_offline.ipynb` trên Kaggle với **Accelerator: None (CPU)** và **Internet: ON**.
   - Bấm **Save Version → Save & Run All** để tải sẵn `llava-1.5-7b-hf` (safetensors, ~14 GB) và wheel `opt_einsum` (không động tới `torch` có sẵn của môi trường Blackwell).
2. **Upload Codebase:**
   - Nén thư mục `sns_quanta_benchmark/` mới nhất và upload thành Kaggle Dataset `sns-quanta-benchmark`.
3. **Train trên RTX PRO 6000 (Internet: OFF):**
   - Mở `notebooks/kaggle_llava_mcl.ipynb` → chọn **GPU RTX PRO 6000**, **Internet: OFF**.
   - **Add Input:** (a) dataset `ucit-llava-mcl` / `mllm-dcl-llava-mcl`, (b) dataset `sns-quanta-benchmark`, (c) Output của notebook `kaggle_pack_llava_offline`.
   - Giữ `OFFLINE_MODE = True` và bấm **Run All**. Notebook sẽ tự nhận diện GPU 96 GB BF16, tự tắt `gradient_checkpointing`, đặt `micro_batch_size=4`, `grad_accum_steps=8`, `eval_batch_size=16`, `eigh_device=cuda:0`, `materialize_threshold=256`, bật KV-cache khi eval và in log tiến độ mỗi 10 optimizer steps.

---

## 5. Kết quả Đầu ra Tự động
Mọi lần chạy sẽ tự động xuất ra thư mục `output_dir`:
- `*_matrix.csv`: Ma trận độ chính xác $T \times T$ ($a_t^{(i)}$).
- `*_tasks.csv`: Loss, Effective Rank $\operatorname{erank}(\Delta W_t)$, `step_ms`, `peak_vram_mb` từng tác vụ.
- `*.json` & `*_partial.json`: Toàn bộ dữ liệu thô + kết quả từng phần cập nhật ngay sau mỗi task.
- `*.md`: Bảng Markdown tổng hợp sẵn (`Transfer`, `Average`, `PostAverage`, `Last`, `BWT`, `Forgetting`, `Effective Rank`) có thể dán trực tiếp vào báo cáo/paper.
- `checkpoints/cl_state_latest.pt`: Checkpoint nguyên tử để Auto-Resume khi vượt quá 12h.
