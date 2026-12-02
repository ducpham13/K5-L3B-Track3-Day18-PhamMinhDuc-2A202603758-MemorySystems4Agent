# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Minh Đức
- MSSV: 2A202603758
- Link repo và commit code đã chạy: K5-L3B-Track3-Day18-PhamMinhDuc-2A202603758-MemorySystems4Agent (branch main)
- Python 3.11+, Windows 11 Pro, cài đặt: `python -m pip install -r lab/config/requirements.txt`, chạy: `python lab/tools/test_lab.py -q` và `python lab/src/benchmark.py`

## Thiết kế CP1–CP3

### Estimator

`estimate_tokens(text)` dùng heuristic đơn giản: `len(text.strip()) // 4`. Trả 0 cho chuỗi rỗng/trắng, số nguyên dương cho chuỗi có nội dung. Dùng chung cho cả Baseline và Advanced.

### UserProfileStore

Mỗi user được ánh xạ tới file `<root_dir>/<sanitized_id>/User.md`. Hàm `_sanitize()` thay thế ký tự không an toàn bằng `_` và kiểm tra path không thoát ra ngoài `root_dir` bằng `Path.is_relative_to()`. CRUD: `read_text` trả chuỗi rỗng nếu file chưa có; `write_text` tạo thư mục nếu cần; `edit_text` thay thế đúng một lần xuất hiện đầu tiên.

### Định dạng hồ sơ

User.md lưu dạng key-value markdown:
```
- name: DũngCT
- location: Huế
- profession: MLOps engineer
```

Khi cập nhật, regex tìm dòng `- <key>: ...` và thay thế toàn bộ; nếu chưa có key thì append dòng mới.

### extract_profile_updates

Tách câu bằng `split_sentences()`, lọc bỏ:
- Câu hỏi (kết thúc `?` hoặc chứa từ khóa hỏi)
- Câu yêu cầu/meta (chứa "nhắc lại", "bạn nhớ", "mình sẽ hỏi"...)
- Câu nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp") trừ khi có "vẫn là" (correction giữ fact cũ)

Xử lý correction: câu có "không còn" + "chuyển sang sống ở X" → cập nhật location = X. Câu "chuyển sang MLOps engineer" → cập nhật profession. Câu "vẫn là backend engineer" → giữ nguyên profession.

### CompactMemoryManager

Mỗi thread có state riêng: `messages`, `summary`, `compactions`. Khi tổng token (summary + messages) vượt `threshold_tokens` và có hơn `keep_messages` tin nhắn, giữ lại `keep_messages` tin cuối, nén phần cũ bằng `summarize_messages()` rồi nối vào summary hiện tại.

### Tách user/thread

Advanced agent dùng `full_thread_id = f"{user_id}::{thread_id}"` để đảm bảo hai user khác nhau không dùng chung thread trong compact memory. Profile store tách biệt tự nhiên theo user_id.

### Baseline vs Advanced

Baseline: giữ lịch sử trong `SessionState` dict theo thread_id, không có persistent memory, không có compact. Thread mới = quên hết.

Advanced: trích fact từ message → cập nhật User.md → append vào compact memory → đọc profile + summary + recent messages → sinh response dựa trên profile facts.

## Hai bảng benchmark CP4

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 3197 | 16282 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 3716 | 22725 | 0.9643 | 4.86 | 225 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 2640 | 22704 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 3008 | 18931 | 0.6667 | 3.75 | 166 | 25 |

### Công thức và phương pháp

- **Quality (0–5):** `recall_score * 3.0 + (0.5 nếu len > 10) + (0.5 nếu len < 500) + min(1.0, matched/total_expected)`. Heuristic đơn giản, không đánh giá ngữ nghĩa thật.
- **Recall:** Chuẩn hóa NFC + casefold, kiểm tra từng expected string có trong response. Tất cả khớp = 1, một phần = 0.5, không có = 0. Danh sách rỗng = 0.
- **Token/prompt:** Cộng tất cả training threads và recall threads. Prompt tokens = tổng context (profile + summary + recent + user message) qua mọi lượt.
- **State sạch:** Mỗi suite dùng `tempfile.TemporaryDirectory()` riêng cho cả Baseline và Advanced.
- **Hai lần chạy:** Kết quả giống hệt nhau (deterministic offline).

## Phân tích và test CP5

### Recall qua instance mới

Advanced nhớ được nhờ User.md trên disk. Khi tạo instance mới, `UserProfileStore` đọc lại file từ cùng `state_dir` → profile facts vẫn còn → response chứa đúng fact.

### Advanced tốn token hơn ở hội thoại ngắn

Ở Standard benchmark, Advanced có prompt_tokens = 22725 vs Baseline = 16282 (nhiều hơn ~40%). Lý do: mỗi lượt Advanced phải đọc profile + summary vào context, dù conversation chưa đủ dài để compact giảm tải. Với conversation ngắn, chi phí thêm profile vào prompt lớn hơn lợi ích compact.

### Compact ở thread dài

Ở Stress benchmark: Advanced prompt = 18931, Baseline = 22704 (Advanced thấp hơn 17%). Với 25 lần compact, lịch sử cũ được nén thành summary ngắn, chỉ giữ 2 recent messages → prompt mỗi lượt sau không tăng tuyến tính.

### Memory growth

Standard: 225 bytes (profile file ngắn). Stress: 166 bytes. File User.md rất nhỏ so với toàn bộ lịch sử hội thoại.

### Giới hạn

- Heuristic extraction dựa trên regex, không hiểu ngữ nghĩa → có thể miss fact diễn đạt khác biệt hoặc ghi nhầm fact từ câu meta.
- Summary bằng heuristic (chọn câu informative) → có thể mất detail quan trọng hoặc giữ detail không cần thiết.
- Recall bằng so khớp chuỗi → câu trả lời đúng ngữ nghĩa nhưng dùng từ khác sẽ bị tính 0.
- Stress recall 0.667: "3 bullet" trong expected nhưng response có "3 bullet" → 1 trong 3 câu recall bị partial match do missing "DũngCT Stress" (tên có space khó match).

### Bốn test cá nhân

1. `test_user_markdown_read_write_edit`: Kiểm tra CRUD của UserProfileStore — read chuỗi rỗng khi chưa có, write rồi đọc lại đúng, edit thay thế đúng, edit trả False khi không tìm thấy, file_size > 0, isolation giữa hai user.
2. `test_compact_trigger`: Tạo CompactMemoryManager với threshold 80, gửi 10 tin dài → compaction xảy ra, summary không rỗng, messages bị cắt, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: Baseline quên ở thread mới; Advanced nhớ qua instance mới (tạo lại từ cùng state_dir).
4. `test_compact_reduces_prompt_load_on_long_thread`: Sau 20 tin dài, Advanced có compaction > 0 và prompt_token_usage thấp hơn Baseline.

### Lỗi đã tìm và sửa

Ban đầu, `extract_profile_updates` không lọc câu yêu cầu ("Nhắc lại tên..."), dẫn tới profile bị ghi đè bởi nội dung recall question (ví dụ: `name: "và mối quan tâm chính của mình"`). Sửa bằng cách mở rộng `_is_question_or_request` với nhiều pattern request hơn. Bằng chứng: recall tăng từ 0.46 lên 0.96 sau khi sửa.

## Bonus và tự đánh giá

Không thực hiện bonus (B1, B2, B3).

Tự chấm:
- C1 (estimator): 5/5
- C2 (CRUD hồ sơ): 10/10
- C3 (compact): 15/15
- C4 (Baseline): 10/10
- C5 (persistent recall): 15/15
- C6 (correction/noise/isolation): 10/10
- C7 (định nghĩa chỉ số): 10/10
- C8 (giao thức benchmark): 10/10
- C9 (test cá nhân): 5/5
- C10 (báo cáo): 10/10
- **Tổng bắt buộc: 100/100**
- **Bonus: 0/10**

## AI, tài liệu tham khảo và khó khăn

- Công cụ AI: Claude Code (Opus 4.6) — hỗ trợ viết code, debug extraction logic, phân tích kết quả benchmark.
- Tự kiểm chứng: Chạy autograder test (27 passed), student test (4 passed), benchmark 2 lần (kết quả deterministic).
- Khó khăn: Xử lý correction/noise trong tiếng Việt bằng regex — cần nhiều iteration để tránh false positive (câu hỏi recall bị extract thành fact) và false negative (correction bị bỏ qua). Giải quyết bằng mở rộng danh sách request patterns và tighten profession/drink regex.
