# ShapeSort — Trợ lý phân loại thẻ hình học

## 1. Ý tưởng

ShapeSort hỗ trợ giáo viên kiểm kê một lô thẻ học hình học: mỗi ảnh chứa một hình tròn, vuông, tam giác hoặc ngôi sao. App phân loại từng ảnh, đếm theo lớp, xuất CSV và tách dự đoán thiếu chắc chắn để người dùng rà lại. Phạm vi thử nghiệm là ảnh tổng hợp nền sáng, nét tối, một hình mỗi ảnh.

Mục tiêu đặt trước khi đo test: accuracy toàn bộ ảnh ≥ 0.90; accuracy trong nhóm tự đếm ≥ 0.95 với coverage ≥ 0.50. Coverage là tỷ lệ ảnh được tự đếm, các ảnh còn lại cần kiểm tra. Đây là công cụ hỗ trợ giáo viên; độ tin cậy softmax không bảo đảm một dự đoán là đúng.

## 2. Dữ liệu (data card)

Tạo riêng cho bài này **3.840 ảnh PNG grayscale 64×64**, bốn lớp cân bằng, 960 ảnh/lớp. Không tải dataset hay dùng ảnh người thật. Có **40 phiên render tổng hợp**; mỗi phiên sinh 24 ảnh/lớp và chia sẻ nền, độ đậm, blur, nhiễu. Vị trí, kích thước, góc quay và dạng tô kín/viền thay đổi theo ảnh. Mỗi ảnh có đúng một hình.

| Tập | Nguồn render | Ảnh | Ảnh/lớp |
|---|---|---:|---:|
| Train | s00–s27 | 2688 | 672 |
| Validation | s28–s33 | 576 | 144 |
| Test | s34–s39 | 576 | 144 |

Chia theo phiên **trước khi render và augmentation**, seed dữ liệu `20261202`. Nguồn không giao nhau; mọi phiên đều có đủ bốn lớp để giảm liên hệ giả giữa kiểu nền và nhãn. Nhãn lấy từ hình học mà chương trình thực sự vẽ, không lấy từ dự đoán của model. Không gán mỗi ảnh độc lập ngẫu nhiên sang các split.

Bằng chứng: [data card](dataset/DATA_CARD.md), [manifest với nhãn/tham số/hash](dataset/manifest.csv), [nguồn và seed](dataset/provenance.json), [audit tự động](docs/data-audit/audit.json). Audit kiểm đủ 3.840 PNG, hash, cân bằng lớp, không trùng ảnh và không giao nguồn. Trợ lý AI đã rà 576 ảnh test trên [12 contact sheet](docs/data-audit/) và ghi [biên bản](docs/data-audit/visual-review.json), chưa thấy nhãn lệch hình. Đây là rà soát có hỗ trợ AI; không khai là đã có người gán nhãn hoặc duyệt độc lập.

Nguồn ảnh: hoàn toàn do code `src/generate_data.py` tạo trong dự án, không có ảnh hay weights bên ngoài cần giấy phép. Ảnh và generator được đưa vào repo để tái tạo học tập/chấm bài; chưa gán giấy phép phát hành dữ liệu riêng. Không có khuôn mặt, biển số hay thông tin cá nhân. Code và tài liệu được triển khai với hỗ trợ AI; số liệu dưới đây đến từ chương trình chạy thật.

## 3. Model và train

Train **ShapeCNN từ đầu**, 141.076 tham số: ba khối Conv3×3 → ReLU → MaxPool, số kênh 12/24/32; sau đó flatten → Linear64 → ReLU → Linear4. Đầu vào được ghép nền trắng nếu có alpha, giữ tỷ lệ bằng padding, chuyển grayscale 64×64 và chuẩn hóa về [-1,1]. App, CLI và evaluator dùng chung preprocessing.

Máy chạy: Intel Core i7-7700HQ 2.80 GHz, Windows 10, Python 3.12.9, PyTorch 2.6.0+cu124, NumPy 2.0.2, Pillow 11.1.0. Cả train và đo chạy trên **CPU, 4 luồng**. Môi trường cục bộ ở `D:\VINAI20K\.venvs\day18`, nằm ngoài repo để tránh đường dẫn Windows quá dài.

Cấu hình chung: seed model 17, batch 96, AdamW, max learning rate 0.002, weight decay 0.0001, OneCycleLR, 12 epoch/lượt. Checkpoint chọn bằng validation accuracy, nếu bằng nhau chọn validation loss thấp hơn; không nạp ảnh test trong train. Hai lượt cùng dữ liệu, model, seed và lịch học; chỉ khác dịch ngẫu nhiên ±4 pixel trên train.

| Lượt | Thay đổi | Epoch chọn | Val accuracy | Val loss | Train (s) |
|---|---|---:|---:|---:|---:|
| baseline | Không thêm augmentation | 12 | 1.000000 | 0.007106 | 38.68 |
| shift4 | Dịch ngẫu nhiên ±4 pixel/ảnh | 12 | 1.000000 | 0.007869 | 36.39 |

Chọn **baseline, epoch 12** vì cùng accuracy nhưng loss thấp hơn. Không có bằng chứng augmentation tốt hơn trên tập validation này. Dùng val của checkpoint đã chọn để quét ngưỡng 0.80–0.99, bước 0.01: ưu tiên coverage cao nhất trong các ngưỡng đạt accuracy tự đếm ≥0.95 và coverage ≥0.50; nếu bằng nhau ưu tiên ngưỡng cao hơn.

Ngưỡng cuối **0.80**: val tự đếm 574/576 ảnh, coverage 0.996528, accuracy nhóm này 1.000000. Ban đầu quy tắc quét có ngưỡng 0 nên chấp nhận toàn bộ; trước khi đo test đã bổ sung sàn 0.80 phục vụ thao tác rà lại. [Bản chọn ban đầu](docs/initial-selection.json) và [bản chốt cuối](models/selection.json) lưu vết thay đổi chính sách; weights không đổi. Lệnh train hiện tại tái tạo trực tiếp chính sách cuối.

Bằng chứng: [log từng epoch](docs/train-log.csv), [quét ngưỡng validation](docs/validation-thresholds.json), [checkpoint](models/final.pt), [ngưỡng](models/conf.txt). Checkpoint khoảng 0.57 MB. SHA256 checkpoint: `5adcf581ffbac27a48103a9d5a7444df4fc9cc24426862dd8b3ff93a6f6a529a`. Bản chọn được khóa trước lượt đo test, thời điểm UTC và hash được ghi trong JSON.

## 4. Đo trung thực

Kết quả test: Accuracy = 0.998264

Đo checkpoint và ngưỡng đã chốt trên **576 ảnh từ sáu nguồn render chưa dùng train/val**, 144 ảnh/lớp. Giữ nguyên test và không dùng kết quả test để chọn lại model, epoch hay ngưỡng.

| Chỉ số | Giá trị |
|---|---:|
| Dự đoán đúng / toàn bộ ảnh | 575 / 576 |
| Accuracy toàn bộ | 99.8264% |
| Macro-F1 | 0.998264 |
| Ảnh được tự đếm | 574 / 576 |
| Coverage | 99.6528% |
| Accuracy trong nhóm tự đếm | 100.0000% (574/574) |
| Ảnh cần kiểm tra | 2 |
| Lỗi phân loại toàn bộ | 1 |
| CPU forward batch 1, p50 / p95 | 0.975 / 1.186 ms |

Latency chỉ đo forward của model, warm-up 15 lần rồi đo 80 lần; chưa gồm đọc file, preprocessing, HTTP hoặc giao diện. Accuracy toàn bộ tính cả các ảnh bị đưa sang rà lại; không loại ảnh khó khỏi mẫu số để nâng số đo.

Tập test có **đúng một lỗi**, nên phân tích toàn bộ lỗi đó thay vì tạo thêm lỗi giả: `s34-circle-11.png`, nhãn thật **circle**, dự đoán **square**, confidence **0.744928**. Ảnh là hình tròn tô kín với biên/nhiễu tổng hợp. Một giả thuyết là mạng còn nhạy với vị trí, kích thước và mẫu biên; chưa có thí nghiệm chứng minh nguyên nhân. Vì confidence <0.80, app không tự tính ảnh này vào tổng hình vuông và yêu cầu kiểm tra. Ảnh bị đưa sang rà còn lại là tam giác được phân loại đúng: cơ chế này có chi phí người dùng kiểm tra thêm.

![Lỗi thật duy nhất trên test](docs/errors/error-01.png)

![Ma trận nhầm lẫn: hàng nhãn thật, cột dự đoán](docs/confusion-matrix.png)

Log đầy đủ: [metric test](docs/test-metrics.txt), [chi tiết từng lớp và latency](docs/test-metrics.json), [dự đoán từng ảnh](docs/test-predictions.csv), [thông tin lỗi](docs/errors.json). Mục tiêu đặt trước đạt trên bộ test tổng hợp này. Sáu phiên test vẫn dùng cùng họ renderer; kết quả không chứng minh khả năng nhận ảnh chụp hay dữ liệu ngoài bốn lớp. Không có kết luận thống kê rằng augmentation kém hơn ngoài tập val đang dùng.

## 5. App

Web local tại `http://127.0.0.1:8018`: tải hoặc kéo thả 1–24 ảnh, thử sáu ảnh mẫu, hoặc vẽ một hình trên canvas. Model trả về nhãn và confidence; app chỉ tăng bộ đếm theo lớp khi confidence ≥0.80, các ảnh còn lại vào nhóm cần kiểm tra. Có xuất CSV từng dự đoán và trạng thái. Ảnh upload xử lý trong bộ nhớ, không gửi dịch vụ cloud hay tự lưu vào dataset.

Demo: docs/demo/

Bộ mẫu gồm bốn ảnh đúng, lỗi test thật và một ảnh đúng nhưng phải rà lại. Bốn ảnh chụp từ app đang chạy minh họa: [trang ban đầu](docs/demo/01-ready.png), [kết quả sáu ảnh và ảnh cần kiểm tra](docs/demo/02-results.png), [mobile](docs/demo/03-mobile.png), [phân loại nét vẽ tam giác](docs/demo/04-drawing.png). Danh sách đầu vào và tình huống: [examples.json](docs/demo/examples.json). Nhãn mẫu chỉ dùng mô tả demo sau khi đo, không đi vào model.

App hỗ trợ một hình hợp lệ trên mỗi ảnh; bộ đếm là số ảnh được chấp nhận theo loại, không phải detector đếm nhiều vật trong một ảnh. Ảnh gần trống được báo lỗi đầu vào. Confidence threshold không phải bộ phát hiện mọi hình ngoài lớp; ảnh lạ vẫn có thể được model đoán tự tin và sai. Người dùng cần kiểm tra khi dùng ảnh khác phân phối đã mô tả.

## 6. Thử nghiệm thêm (tuỳ chọn)

Đã thực hiện ablation một yếu tố: augmentation dịch ±4 pixel so với baseline, cùng split, seed, kiến trúc và 12 epoch. Cả hai đạt val accuracy 1.0; baseline có loss 0.007106 so với 0.007869 của shift4 nên được chọn. Đây là so sánh trên val; chỉ model cuối được đo test. Không thể kết luận augmentation vô ích nói chung khi bộ tổng hợp dễ và các ảnh đã đa dạng vị trí/góc quay.

## 7. Hạn chế và bước tiếp

Dataset chỉ gồm hình học sinh bằng một họ renderer; các phiên khác nhau vẫn cùng quy trình vẽ. Chưa có nhãn/test ảnh chụp điện thoại hoặc đánh giá người dùng độc lập. Mạng phân loại đóng bốn lớp nên chữ, vật lạ, ảnh nhiều hình, nét vẽ rất khác hoặc nền tối có thể bị đoán sai với confidence cao. Hai ảnh cần rà trên test không chứng minh cơ chế từ chối đủ tốt ngoài thực tế.

Nếu có thêm một tuần: thu thập thẻ thật ở các buổi chụp/thiết bị khác nhau; rà nhãn bởi người học; tạo một test mới giữ riêng; bổ sung nhãn không hợp lệ và đánh giá calibration; đo thời gian đầu-cuối và công sức rà lại. Chọn thay đổi trên val mới trước khi mở test mới. Không dùng các ảnh lỗi test hiện tại để tiếp tục chọn model rồi báo lại cùng test như một phép đo độc lập.

## 8. Cách chạy lại

Từ gốc repo, Python 3.10 trở lên. Bản đã nộp chứa sẵn dataset, weights, log và demo; không cần tải dữ liệu/model bên ngoài. Trên Windows dùng môi trường đường dẫn ngắn ngoài repo:

```powershell
$LabVenv = Join-Path $env:TEMP 'ai20k-day18'
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv 'Scripts\python.exe'
& $LabPython -m pip install -r requirements.txt
& $LabPython -m src.app --port 8018
```

Mở `http://127.0.0.1:8018`, bấm “Thử bộ ảnh minh họa”. Máy đang làm bài đã có môi trường tại `D:\VINAI20K\.venvs\day18\Scripts\python.exe`; có thể dùng trực tiếp đường dẫn đó thay cho `$LabPython`.

Kiểm tra dữ liệu, chạy CLI, checker và test:

```powershell
& $LabPython -m src.audit_data --output runs/recheck-audit
& $LabPython -m src.predict dataset/images/test/s34-circle-00.png dataset/images/test/s34-square-00.png --output runs/cli-prediction.json
& $LabPython -X utf8 verify.py
& $LabPython -m unittest discover -s tests -v
```

Tái tạo train/đo trong thư mục mới để giữ nguyên bằng chứng đã nộp:

```powershell
& $LabPython -m src.train --out runs/reproduce
& $LabPython -m src.evaluate --models runs/reproduce/models --out runs/reproduce/docs
```

Lệnh train dùng đúng 12 epoch cho mỗi cấu hình và chọn trên val. Lệnh evaluate dùng weights/ngưỡng vừa chốt. Chỉ chạy một lần vào thư mục đầu ra mới; chương trình từ chối ghi đè bản chọn hoặc số đo test đã tồn tại. Khi tái tạo lại, dùng một đường dẫn mới khác `runs/reproduce`.

Đã chạy lại đầy đủ hai lượt train và đánh giá với cùng quy tắc: hash checkpoint, dự đoán từng ảnh và toàn bộ accuracy/coverage/F1 khớp chính xác với bản đầu. Bằng chứng: [reproducibility.json](docs/reproducibility.json). Thời gian chạy có dao động và không bị ép bằng nhau.

Kiểm thử giao diện thực tế có chín mục đạt, không có JavaScript exception: [browser-checks.json](docs/demo/browser-checks.json). Có thể tái tạo ảnh demo và kiểm thử trình duyệt sau khi app chạy:

```powershell
& $LabPython -m pip install -r requirements-dev.txt
& $LabPython -m playwright install chromium --no-shell
& $LabPython tools/capture_demo.py --output runs/reproduced-demo
```

Tái tạo dữ liệu từ seed vào thư mục mới nếu cần:

```powershell
& $LabPython -m src.generate_data --output runs/reproduced-dataset
& $LabPython -m src.audit_data --dataset runs/reproduced-dataset --output runs/reproduced-audit
```

Ảnh, manifest và weights dưới 50 MB mỗi file. `runs/` chỉ chứa lượt thử/tạm và bị Git bỏ qua; mọi bằng chứng chính nằm trong `dataset/`, `models/`, `docs/`. README, rubric, checker và test starter được giữ nguyên. Khi nộp cần push đầy đủ lên repo public, kiểm demo/log trên GitHub và gửi link LMS.
