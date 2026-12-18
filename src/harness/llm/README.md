# harness/llm

Web/CLI UC1 dùng `settings.py` để chọn `openai` (mặc định) hoặc `openrouter` qua
`LLM_PROVIDER`. `openai.py` dùng SDK OpenAI; `openrouter.py` dùng lại chuẩn
Chat Completions/tools với endpoint OpenRouter. Cấu hình trong `.env.example`;
web ưu tiên `.env`, CLI dùng biến môi trường. Key/model tách riêng theo provider.
Adapter `anthropic.py` vẫn giữ tương thích cho code Python/benchmark hiện có.

Kết nối model. Phần còn lại của hệ thống chỉ biết các kiểu trong `base.py`.

- `base.py`: `Message`, `ToolCall`, `Usage`, `Pricing`, `LLMResponse`, `LLMClient` (Protocol).
- `fake.py`: `FakeLLM` chạy theo kịch bản, dùng để test offline.
- `anthropic.py`: `AnthropicClient`, đổi qua lại giữa kiểu của ta và Anthropic Messages API.

Tự sửa schema (tối đa 2 lần) nằm ở `agents/loop.py`: model nộp kết quả bằng một tool đặc biệt
và lỗi validate được đưa lại cho nó qua chính kênh tool result.

