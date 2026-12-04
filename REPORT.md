# Nguyễn Đình Trường (2A202603837) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & Model:** Phát hiện đồ bảo hộ lao động trên công trường (object detection, 12 lớp) bằng model nhỏ `yolo26n.pt` (Ultralytics `8.4.226`).
- **Dữ liệu & Split:** Dùng bộ mặc định `construction-ppe` (1.000 ảnh công trường, 12 lớp, license **CC BY 4.0**), chuẩn bị qua `tools/prepare_data.py --source construction-ppe` để chia tách biệt thành **600 train / 200 val / 200 test** (`seed=0`), đảm bảo không trùng ảnh giữa các tập.
- **Metric:** Metric chính là `map50_95` trên tập `val`; metric phụ theo dõi sát là `recall` (kèm `map50` và `precision`).
- **Người dùng & Chi phí lỗi:** Kỹ sư an toàn lao động (HSE) hoặc hệ thống camera giám sát công trường. Trong bối cảnh an toàn lao động, **lỗi bỏ sót (False Negative — không phát hiện công nhân thiếu đồ bảo hộ)** đắt hơn nhiều so với lỗi báo nhầm (False Positive — người vận hành kiểm tra lại ảnh trong vài giây), vì vậy cần theo dõi `recall` song song với `map50_95`.

## 2. Baseline

- **Cấu hình (`base_s0`):** `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, lịch LR mặc định `linear`, chạy trên **Tesla T4** (Google Colab, `Python 3.13.16`, `torch 2.14.1+cu130`), hết **7.97 phút**.
- **Optimizer & LR thật sự:** Đặt tường minh `optimizer=AdamW` và `lr0=0.002` (không dùng `optimizer=auto` vì `auto` sẽ bỏ qua `lr0`). Theo `runs/base_s0/results.csv`, `lr/pg0` bắt đầu ở `0.000649` (epoch 1), đạt đỉnh `0.001852` ở epoch 3 (do lịch linear giảm ngay trong 3 epoch warmup), rồi giảm tuyến tính về `0.000086` ở epoch 30.
- **Kết quả trên `val` (`runs/base_s0/eval_val.json`):** `map50_95 = 0.5167`, `map50 = 0.7395`, `precision = 0.8540`, `recall = 0.6765` (`n_classes_seen = 12`).
- **Lệnh chạy lại:**

```bash
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
```

## 3. Chẩn đoán

![Đường cong huấn luyện và LR của base_s0](runs/base_s0/n20_curves.png)

![Chi tiết toàn bộ loss và metric của base_s0](runs/base_s0/results.png)

- **Phân tích đường cong (`n20_curves.png` & `results.csv`):**
  - `train/box_loss` giảm đều từ `1.7018` xuống `1.1688`; `val/box_loss` cũng giảm liên tục từ `1.8472` xuống `1.1073` (đạt giá trị thấp nhất ở cuối epoch 30) → **không có dấu hiệu overfit**.
  - `val mAP50-95` tăng nhanh đến khoảng epoch 15 (`~0.47`) rồi tăng chậm dần và đạt đỉnh muộn ở epoch 29 (`0.5163` trong log, `0.5167` khi eval `best.pt`). Trong khi đó `lr/pg0` giảm tuyến tính khá sớm ngay sau epoch 3.
  - Trên `val`, `precision = 0.8540` khá cao nhưng `recall = 0.6765` còn khiêm tốn → mô hình đang thiên về dự đoán chắc chắn và **bỏ sót khoảng 32% đối tượng** trên tập `val` (`n_classes_seen = 12`). *(Lưu ý: ảnh xem trước `runs/_val/base_s0_val/val_batch*_pred.jpg` chưa được đóng gói trong `n20_submission.zip`; nếu còn giữ phiên Colab/Drive, nên tải 2–3 ảnh lỗi `val` vào `figures/` và bổ sung mô tả lỗi cụ thể tại đây.)*
- **3 giả thuyết kiểm được:**
  1. **Giả thuyết lịch LR (`wsd`):** Vì `val/box_loss` vẫn giảm đến cuối epoch 30 và không overfit, giữ LR ở mức cao (`0.002`) lâu hơn (80% số epoch) rồi mới hạ nhanh bằng `1-sqrt` cooldown ở 20% cuối (`--schedule wsd --decay 0.2`) sẽ giúp mô hình hội tụ tốt hơn linear decay.
  2. **Giả thuyết augmentation độ sáng (`hsv`):** Tăng biến thiên độ sáng `hsv_v=0.6` (so với mặc định `0.4`) giúp mô hình khái quát tốt hơn khi ánh sáng ngoài công trường gắt hoặc thiếu sáng.
  3. **Giả thuyết LP-FT (`lpft`):** Đóng băng 10 lớp đầu trong 10 epoch đầu rồi mở toàn bộ với LR nhỏ hơn (`0.1x`) để tránh phá vỡ đặc trưng pretrained khi fine-tune trên 600 ảnh.

## 4. Thí nghiệm

Metric chính: **`map50_95`** (val) · Metric phụ: **`recall`** (val). Tất cả chạy trên Tesla T4 với `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `optimizer=AdamW`, `lr0=0.002`, mỗi run chỉ đổi **một** yếu tố so với `base`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | map50_95 (val) | recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (linear schedule, `seed=0`) | Baseline | 0.5167 | 0.6765 | 7.97 | Ổn định, chưa overfit |
| `wsd_s0` | `--schedule wsd --decay 0.2` | Giữ LR ổn định 80% đầu giúp hội tụ tốt hơn | 0.5200 | 0.6798 | 7.80 | Tăng cả mAP (+0.0033) và recall (+0.0033) |
| `hsv_s0` | `hsv_v=0.6` (mặc định `0.4`) | Tăng biến thiên sáng giúp tổng quát hơn | 0.5128 | 0.6686 | 7.79 | Thất bại nhẹ (-0.0039 mAP, -0.0079 recall) |
| `lpft_s0` | `--lpft 10 --freeze-layers 10` (`ft_lr_mult=0.1`) | Đóng băng backbone giữ đặc trưng pretrained | 0.4882 | 0.6212 | 7.80 | Thất bại (-0.0285 mAP, -0.0553 recall) |
| `base_s1` | Baseline ở `seed=1` | Đo độ ổn định theo seed | 0.5146 | 0.6746 | 7.82 | Sát `base_s0` (-0.0021 mAP) |
| `wsd_s1` | `--schedule wsd --decay 0.2` ở `seed=1` | Kiểm tra ghép cặp với `base_s1` | 0.5176 | 0.6871 | 7.68 | Tiếp tục nhỉnh hơn `base_s1` ở cả 2 metric |

![So sánh val mAP50-95 giữa các cấu hình ở seed 0](runs/val_bars.png)

- **Giải thích kết quả:**
  - **`wsd` cải thiện nhẹ và nhất quán:** Trong `wsd_s0`, `lr/pg0` giữ ở đỉnh `0.002` lâu hơn trước khi hạ về `0.000193`, nhờ đó giảm bớt việc LR tụt quá sớm như linear schedule.
  - **`hsv_v=0.6` làm giảm nhẹ (`-0.0039`):** Tăng biên độ đổi sáng quá mạnh có thể làm mất thông tin tương phản/màu sắc hữu ích của các lớp bảo hộ hoặc đẩy phân phối ảnh train lệch khỏi tập `val`.
  - **`lpft` giảm mạnh (`-0.0285`):** Với ngân sách chỉ 30 epoch, 10 epoch đầu đóng băng backbone và 20 epoch sau LR bị giảm còn `0.0002` (rồi giảm tuyến tính về `0.000012`) khiến backbone không đủ bước cập nhật để thích nghi với 12 lớp PPE nhỏ trên công trường (precision tăng lên `0.9025` nhưng recall tụt sâu còn `0.6212`).

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Kết quả ghép cặp trên 2 seed (`seed = 0, 1`) từ `tools/compare.py` (`runs/compare_base_vs_wsd_val_map50_95.json` và `runs/compare_base_vs_wsd_val_recall.json`):

| Metric (val) | Seed 0 (`base` → `wsd`, `B-A`) | Seed 1 (`base` → `wsd`, `B-A`) | Trung bình `B-A` | Khoảng `[min, max]` ($n=2$) | `p_signflip` |
|---|---|---|---:|---:|---:|
| `map50_95` | `0.5167` → `0.5200` (`+0.00330`) | `0.5146` → `0.5176` (`+0.00297`) | `+0.00314` | `[+0.00297, +0.00330]` | `0.500` |
| `recall` | `0.6765` → `0.6798` (`+0.00335`) | `0.6746` → `0.6871` (`+0.01258`) | `+0.00797` | `[+0.00335, +0.01258]` | `0.500` |

- **Diễn giải trung thực:** Khoảng `[min, max]` của cả `map50_95` và `recall` đều **không cắt 0** (`wsd` tốt hơn `base` trên cả hai seed, đồng thời không đánh đổi `recall` lấy `map50_95`). Tuy nhiên, với $n=2$ cặp seed thì giá trị $p$ nhỏ nhất có thể là `0.500`, và mức tăng `map50_95` chỉ khoảng `+0.003`. Do đó kết quả mới cho thấy **tín hiệu dương nhất quán theo cùng một hướng**, chưa đủ cỡ mẫu seed để khẳng định chứng minh thống kê chắc chắn.

## 6. Ngưỡng

![Đường cong precision, recall và F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

- **Quy tắc chọn trên `val` (`tools/calibrate.py runs/wsd_s0`, quy tắc `f1`):**
  - Ngưỡng tối ưu F1 được chọn trên `val` (`runs/wsd_s0/threshold.json`): **`conf = 0.4104`** → `precision = 0.8955`, `recall = 0.6672`.
  - So với ngưỡng mặc định của thư viện (**`0.2503`**): `precision = 0.7904`, `recall = 0.7095`.
- **Khuyến nghị cho người dùng ở mục 1:** Ngưỡng `0.4104` đạt cân bằng F1 tốt nhất và giảm báo nhầm (`precision` gần `0.90`), phù hợp cho báo cáo chuẩn. Tuy nhiên, vì bài toán giám sát an toàn công trường có chi phí **bỏ sót** cao hơn báo nhầm, khi triển khai thực tế đội HSE nên hạ ngưỡng về vùng **`0.25`** (đẩy `recall` lên `0.7095` trong khi `precision` vẫn đạt `0.7904`) hoặc dùng `--rule recall` với mục tiêu recall phù hợp.

## 7. Test (một lần)

- **Số lượt đo test:** **`1 lần`** (xác nhận trong `runs/TEST_LOG.txt`: `2026-12-04 14:33:48	wsd_s0	threshold=0.4104`).
- **Kết quả trên tập `test` (`runs/wsd_s0/eval_test.json`, dùng model `wsd_s0` và ngưỡng đã khóa `0.4104`):**
  - `map50_95 = 0.5247` (so với `val`: `0.5200`, chênh `+0.0047`)
  - `map50 = 0.7373` (so với `val`: `0.7418`, chênh `-0.0045`)
  - `precision = 0.8622` (so với `val` tại ngưỡng `0.4104`: `0.8955`, chênh `-0.0333`)
  - `recall = 0.6735` (so với `val` tại ngưỡng `0.4104`: `0.6672`, chênh `+0.0063`)
- **Nhận xét:** Kết quả trên `test` rất sát với `val` (`map50_95` cao hơn nhẹ `+0.0047`, `recall` giữ nguyên mức `~0.67`), cho thấy không bị overfit vào tập `val` hay ngưỡng đã chọn.

## 8. Hạn chế và bước tiếp

- **Hạn chế hiện tại:**
  - Mới chạy **2 seed** (`s0`, `s1`) cho `base` và `wsd` nên chưa tính được 95% bootstrap CI (cần ≥ 5 seed) và $p_{\text{signflip}} = 0.500$.
  - Ngân sách 30 epoch với model nhỏ `yolo26n.pt` vẫn cho thấy loss giảm ở cuối chu kỳ; các kỹ thuật mới chỉ thử đơn lẻ (chưa thử tăng số epoch hay tăng kích thước ảnh `imgsz=800` cho vật nhỏ).
  - Tập `val` 200 ảnh được dùng để chọn kỹ thuật và chọn ngưỡng; chưa trích xuất lưu ảnh lỗi `val` vào `figures/` trong repo.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:**
  1. Chạy thêm `seed = 2, 3, 4` cho `base` và `wsd` để đủ 5 cặp seed tính 95% bootstrap CI.
  2. Thử tăng thời lượng (`epochs=60`) và độ phân giải (`imgsz=800`) hoặc model `yolo26s.pt` để cải thiện `recall` cho các đối tượng nhỏ hoặc bị che khuất.
  3. Bổ sung 500 ảnh vào các điều kiện thiếu sáng/góc xa và hiệu chỉnh ngưỡng theo `--rule recall --target 0.75` cho đúng ưu tiên an toàn lao động.

## 9. Cách chạy lại

- **Môi trường thực nghiệm:** Chạy bằng [notebooks/n20_colab.ipynb](notebooks/n20_colab.ipynb) trên Google Colab GPU **Tesla T4** (`Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`, commit gốc `e077e8a`).
- **Lệnh chạy lại đầy đủ từ repo sạch:**

```bash
pip install -r requirements.txt

# 1. Chuẩn bị dữ liệu (600 train / 200 val / 200 test)
python tools/prepare_data.py --source construction-ppe

# 2. Baseline (seed 0) + đánh giá val + vẽ đường cong chẩn đoán
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
python tools/plots.py runs/base_s0

# 3. Thử 3 kỹ thuật trên seed 0
python tools/train.py --name wsd_s0 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name hsv_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name lpft_s0 --reuse --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml --reuse

python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png

# 4. So sánh ghép cặp trên seed 1, chọn ngưỡng trên val và đo test 1 lần
python tools/train.py --name base_s1 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name wsd_s1 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml --reuse

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse

# 5. Kiểm tra cấu trúc hồ sơ nộp bài
python verify.py
```
