# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho baseline và tất cả các vòng train với cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test (gồm 27 ảnh có vật và 3 ảnh 0 box đạt ngưỡng: `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`), tổng cộng 105 box gồm `car`: 86, `truck`: 8, `pedestrian`: 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python tools/al.py init --seed 42` để chọn ngẫu nhiên có kiểm soát 20 ảnh trải đều qua các đoạn ghi trong `pool`, đồng thời đảm bảo khoảng cách tối thiểu 3 giây giữa hai ảnh cùng đoạn ghi nhằm tránh trùng khung hình, tăng độ đa dạng bối cảnh khởi đầu và giữ khả năng tái lập.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng thống nhất theo `docs/GUIDELINE.md` cho cả bộ test và tất cả các vòng train; đặc biệt giữ chặt ngưỡng chiều cao tối thiểu 16 px trên ảnh 480x300, bỏ hẳn các xe ở quá xa dưới 16 px (ví dụ `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`) và giữ nhất quán quy tắc pickup thùng thường thuộc `car`, xe tải chuyên dụng/thùng kín thuộc `truck`.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.609 | 0.786 | 0.733 | 0.759 | 0.831 | 0.258 | 0.739 |
| round0 | 20 | 0.656 | 0.854 | 0.781 | 0.816 | 0.882 | 0.413 | 0.674 |
| round1 | 35 | 0.722 | 0.808 | 0.800 | 0.804 | 0.895 | 0.494 | 0.777 |
| round2 | 50 | 0.676 | 0.789 | 0.819 | 0.804 | 0.904 | 0.370 | 0.753 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 8 / 1 / 10 / 9 | `d19_102.jpg` (độ bất định 0.9669, 6 box ở conf >= 0.05) và `d19_085.jpg` (0.8534, 12 box): cảnh đông vật, nhiều xe chồng lấn và có `truck` bị che khuất một phần phía sau `car` cùng vật ở mép ảnh khiến confidence của nhiều box rơi quanh 0.5. |
| round2 | 15 / 15 | 42 / 7 / 0 / 10 / 4 | `d19_288.jpg` (độ bất định 0.8759, 10 box ở conf >= 0.05) và `d19_129.jpg` (0.7108, 10 box): nhiều xe đỗ/di chuyển nối đuôi dày đặc ở khoảng cách trung bình đến xa, bị che một phần và sát mép ảnh nên model phân vân vị trí biên và dễ sót xe nhỏ. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với baseline COCO (`mAP50 = 0.609`, `F1 = 0.759`), tất cả các vòng sau khi fine-tune đều vượt trội: `round0` đạt `0.656` (+0.047), `round1` đạt đỉnh `0.722` (+0.113), và `round2` đạt `0.676` (+0.067). Ở mức từng lớp sau vòng cuối `round2` so với baseline: `car` tăng mạnh từ `0.831` lên `0.904` (+0.073), `truck` tăng từ `0.258` lên `0.370` (+0.112, đạt đỉnh `0.494` ở `round1`), `pedestrian` tăng từ `0.739` lên `0.753` (+0.014, đạt đỉnh `0.777` ở `round1`). Đồng thời `Recall` tổng tăng đều qua mọi vòng (`0.733 -> 0.781 -> 0.800 -> 0.819`), cho thấy model thích nghi tốt hơn với góc camera hành trình và quy ước nhãn của bài so với trọng số COCO gốc.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện ổn định và cao nhất là `car` (và biên độ tăng đỉnh lớn nhất là `truck` ở `round1`):** `AP50 car` tăng liên tục ở cả 3 vòng (`0.831 -> 0.882 -> 0.895 -> 0.904`) vì đây là lớp chiếm đa số trong cả dữ liệu train (36 + 65 + 58 = 159 box) lẫn test (86 box), giúp đầu phát hiện học chắc đặc trưng ở nhiều khoảng cách.
  - **Kém nhất và biến động mạnh nhất là `truck` (`AP50 = 0.370` ở `round2`, giảm từ `0.494` ở `round1`):** Nguyên nhân chính là mất cân bằng lớp nghiêm trọng: trong toàn bộ 50 ảnh train chỉ có vỏn vẹn 6 box `truck` (vòng 0 có 2, vòng 1 có 4, **vòng 2 có 0 box `truck`** trong khi thêm tới 58 box `car`). Tỷ lệ `truck` bị loãng khiến model ở `round2` thiên về dự đoán `car` cho xe kích thước lớn, trong khi bộ test chỉ có 8 box `truck` nên chỉ cần sai lệch 1-2 box là `AP50 truck` tụt mạnh.
- **Lỗi theo ID ảnh (trên `round2`, `FN = 19`, `FP = 23`):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_042.jpg`: Bộ test có 4 vật (2 `car`, 1 `truck`, 1 `pedestrian`), nhưng `round2` chỉ bắt được 1 `car` ở gần bên trái (`conf 0.77`), bỏ sót 1 `car` ở xa (cao 20 px), 1 `truck` ở xa (cao 22 px) và 1 `pedestrian` mảnh (11x32 px). Giả thuyết: các vật nhỏ/mảnh ở khoảng cách xa có ít điểm đặc trưng trên ảnh 480x300 và lớp `truck`/`pedestrian` còn rất ít mẫu trong tập train.
    - `d19_272.jpg`: Có 4 box `truck` nhưng `round2` không dự đoán đúng `truck` nào (bỏ sót 2 `truck` và dự đoán nhầm 2 `truck` còn lại thành `car` với `conf 0.62` và `0.55`). Giả thuyết: thiếu dữ liệu `truck` ở vòng 2 khiến ranh giới phân biệt `truck` với `car` suy yếu.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_253.jpg`: Tại đúng vị trí 1 chiếc xe tải (`xtl=104, ytl=128, xbr=142, ybr=169`), model phát sinh hai box chồng khít nhau gồm `truck` (`conf 0.97`) và thêm một box `car` thừa (`conf 0.70`), ngoài ra còn báo thừa 1 `car` (`conf 0.67`) và 1 `pedestrian` (`conf 0.63`). Giả thuyết: do NMS tách theo lớp và dữ liệu train mất cân bằng mạnh về phía `car`, cùng một xe tải vừa kích hoạt điểm `truck` vừa kích hoạt điểm `car` vượt ngưỡng 0.25.
    - `d19_068.jpg`: Ảnh test có 0 box hợp lệ (xe ở xa thấp hơn ngưỡng 16 px), nhưng `round2` dự đoán 1 `car` (`conf 0.89`, cao 16.4 px). Giả thuyết: đối tượng nằm đúng ranh giới 15-16 px nên box dự đoán hơi nới ra và vượt ngưỡng kích thước của guideline.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh vòng 0 (`init --seed 42`) phân bố đều nhưng chứa nhiều cảnh đơn giản/thưa (4 ảnh 0 box, trung bình chỉ **2.15 box/ảnh** với tổng 43 box).
  - Ngược lại, 30 ảnh do model chọn ở vòng 1 và vòng 2 **không có ảnh trống nào** và mật độ đối tượng cao gấp đôi (**4.93 box/ảnh** ở vòng 1 với 74 box, **3.93 box/ảnh** ở vòng 2 với 59 box), tập trung vào khung cảnh đông xe, nhiều vật che khuất một phần và gần mép ảnh. Đồng thời số box xóa/đổi lớp khi soát pre-label giảm từ vòng 1 (9 xóa, 1 đổi lớp) sang vòng 2 (4 xóa, 0 đổi lớp), cho thấy pre-label ngày càng sát hơn. Tuy nhiên, chiến lược chọn ảnh theo độ bất định chung không ràng buộc cân bằng lớp nên ở vòng 2 chỉ chọn về hầu hết `car` (58 `car`, 0 `truck`, 1 `pedestrian`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi (`R04`, `R05`, `R06`) giới hạn cách diễn giải kết quả như thế nào?**
  - Cỡ mẫu rất nhỏ ở các lớp hiếm (chỉ 8 `truck` và 11 `pedestrian` trên tổng 105 box), nên phương sai đánh giá rất lớn: chỉ cần thay đổi thứ tự confidence hoặc thêm 1 FP ở lớp `truck` đã làm `AP50 truck` chênh hơn 0.12 và kéo `mAP50` chung thay đổi mạnh. Vì vậy không nên kết luận tuyệt đối chỉ dựa vào một vài phần trăm chênh lệch mAP50.
  - Chỉ đến từ 3 đoạn ghi nên sự đa dạng về điều kiện ánh sáng, thời tiết, loại đường và mật độ người đi bộ còn hạn chế; điểm cao trên 30 ảnh test này chưa đảm bảo model tổng quát hóa tốt sang bối cảnh khác (ban đêm, trời mưa, phố đông người).
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (tổng 50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc trong quỹ thời gian bài lab, đồng thời kết quả `round2` cho thấy việc tiếp tục lấy mẫu thuần theo độ bất định chung đã không bổ sung được mẫu `truck`/`pedestrian` mà làm loãng lớp hiếm.
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp vòng 3 kết hợp ưu tiên chọn ảnh có chứa lớp hiếm (`truck`, `pedestrian`) để cân bằng phân bố dữ liệu train thay vì chỉ lấy toàn `car`; (2) mở `results/round2/preview.jpg` rà soát trực quan kỹ hơn các trường hợp nhầm `truck`/`car` và ranh giới 16 px; (3) thử nghiệm tách riêng (không dùng điểm test để chọn siêu tham số) cấu hình mạnh hơn như `yolo26s.pt` hoặc tăng cường dữ liệu cho lớp hiếm để đánh giá khả năng cải thiện `AP50 truck` và `pedestrian`.