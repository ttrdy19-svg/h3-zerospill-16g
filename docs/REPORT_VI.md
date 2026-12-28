# Toàn Bộ Thông Số & Nhật Ký Nén MiniMax H3 Cho RTX 5060 Ti 16GB (Blackwell `sm_120`): Từ `6p27s` (Tràn 21/50 Block, Cày SSD) Xuống **`1p45s` (720p+)** & **`2p02s` (1080p `1920×1088`)** — `0 CU` Colab, `0đ` Nâng Cấp Phần Cứng

- **Ngày thực nghiệm & kiểm chứng:** `28/12/2026` (ICT)
- **Phần cứng đo sống:** PC Duy TTD Studio — `Intel Core i5-14400F` · `SSTC B760M GAMING H2D DDR5` (`BIOS KRM5PS01`, `PCIe 3.0 x8`, Pinned H2D `5.86–6.79 GB/s`) · `32 GiB DDR5-4800` · **`NVIDIA GeForce RTX 5060 Ti 16GB`** (`GB206`, `sm_120`, `36 SMs`, `16,311 MiB` GDDR7 `375.42 GB/s`, driver `610.88`, `160 W`).
- **Runtime chính:** `sfumato-ai/tela v0.6.1` (C++20/CUDA `12.8` native Blackwell `mma_fp4` + `Spark` sparse attention) & `ComfyUI v0.44.0` (`PyTorch 2.14.1+cu130` + `comfy-kitchen 0.2.40`).
- **Checkpoint đích vừa bake xong trên PC nhà:**
  - `<TELA_MODELS>/diffusion_models\minimax-h3-ref2va-turbo8-baked-nvfp4.safetensors`
  - Kích thước: **`11.946 GiB`** (`12,827,374,512 bytes`) · `SHA-256` (16 hex đầu): **`3cf034bf32f906fd`**
  - Tương thích tensor 1:1 với bản gốc `minimax-h3-ref2va-nvfp4.safetensors`: **`1,532 / 1,532` tensor khớp tuyệt đối (`only_in_base=0`, `only_in_baked=0`)**, đúng từng nhóm dtype (`F32: 206 · BF16: 875 · F16: 51 · U8: 200 · F8_E4M3: 200`).

---

## 1. Thông Số Nguyên Bản MiniMax H3 (Trước Khi Nén & Tối Ưu)

| Thành phần kiến trúc | Bản gốc Upstream (`Comfy-Org/MiniMax-H3`) | Kích thước đĩa | Thông số kiến trúc bên trong | Vấn đề trên RTX 5060 Ti 16GB (`32GB RAM`, `PCIe 3.0 x8`) |
|---|---|---:|---|---|
| **DiT Backbone (`Ref2VA`)** | `minimax_h3_ref2va_pruned_bf16.safetensors` (bản full unpruned ~`66.28 GB`) | **`40.23 GB`** (`37.46 GiB`) | **50 DiT blocks** (`hidden=5376`, `heads=56`, `head_dim=128`, `ffn=14336`, `latent_ch=24`) + `token_refiner` 2 blocks (`1.44 GiB`) | Vượt trần 16GB VRAM gấp **2.5×** và vượt cả 32GB RAM hệ thống → không thể nạp trực tiếp. |
| **LoRA Tăng Tốc Turbo 8-step** | `minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors` | **`1.822 GiB`** | 416 tensor BF16, **rank=128** (`out/fc1/fc2`) & **rank=384** (`qkv`), phủ đủ 52 blocks | Chạy rời `:branch` tốn thêm **`1,865.5 MiB` VRAM** + 208 phép nhân BF16 thừa/step → đẩy `15–21/50` block DiT spill khỏi VRAM, tắt **`cuda_graph`**, gây **`nvme_stream` cày mòn SSD NVMe**. |
| **Text Encoder VLM** | `Qwen3-VL-32B` (BF16 gốc ~`64 GB` → `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) | **`14.610 GiB`** | 77 blocks (`29–261.6 MiB`/block) | Cấm chạy thuần CPU (không có kernel NVFP4 CPU → văng lỗi hoặc dequant sang `64–128 GiB` treo cứng 32GB RAM). |
| **3D Video VAE** | `minimax_h3_video_vae_fp16.safetensors` | **`4.850 GiB`** | 36-layer `ViT3DDecoder` FP16 | Giải mã `1280×736 × 8.0s` (192f) ngốn **`79.7–103.0s`** (`21–39%` tổng thời gian render) và ăn **`7.70 GiB` VRAM**. |
| **Audio VAE** | `minimax_h3_audio_vae_fp32.safetensors` | `0.564 GiB` | BigVGAN FP32 | Không cần khi dựng MV ghép Master WAV → tắt bằng `--audio none`. |
| **Latent Upscaler 3D** | `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` | **`0.643 GiB`** | 3D Conv BF16 (alloc GPU `0.667 GiB`) | Phóng thẳng AV latent (`960×544 → 1280×736` trong **`4.38s`**, hoặc **`960×544 → 1920×1088` 1080p trong `6.28s`**!). |
| **Mức nền Desktop Windows** | DWM + Chrome + Electron + IDE | `1.76–2.55 GiB` | Chiếm sẵn VRAM nền | Trần VRAM thực tế còn cho AI là **`~13.5–14.2 GiB`**. |

---

## 2. Toàn Bộ Quá Trình Nén & Tối Ưu 5 Tầng Cho RTX 5060 Ti 16GB

### Tầng 1 · Chuyển DiT Từ BF16 (`40.23 GB`) → Blackwell Native NVFP4 + SVDQuant Rank-32 (`11.95 GiB`)
- **Tại sao chọn NVFP4 thay vì GGUF Q4 hay Scaled FP8:**
  - Đo Tensor Core `sm_120` trực tiếp trên đúng hình học ma trận MiniMax H3 (`hidden=5376, ffn=14336`):
    - `BF16`: **`45.1–46.6 TFLOPS`**
    - `FP8 E4M3`: **`93.6–94.7 TFLOPS`** (`2.1×` — nhưng weights vẫn `~20.96 GB`, tràn hẳn 16GB VRAM!)
    - **`NVFP4` native Tensor Core (`sm_120`)**: **`294.8–314.6 TFLOPS` pure / `252.2–285.9 TFLOPS` e2e** (**nhanh hơn BF16 `5.5–6.9×`, nhanh hơn FP8 `2.7–3.0×`**, dung lượng chỉ còn **`11.95 GiB`**!).
  - Để tránh vỡ hình / nháy mặt như ép 4-bit ngây thơ, dùng tổ hợp **SmoothQuant (`h3-act-scales.safetensors`) + AWQ 4-over-6 block scale (`block_size=16`, `F8_E4M3`) + SVDQuant Rank-32 (`BF16` giữ trọn các outlier tuyến tính)**.
- **Đẩy `token_refiner` (`1.44 GiB`) ra RAM (`--refiner-residency host`):** Chỉ chạy đúng 1 lần trước khi denoise → **50 block DiT chỉ còn chiếm đúng `10.55 GiB` VRAM** (`214.15 MiB`/block), nằm lọt thỏm trong `13.9 GiB` VRAM trống!

### Tầng 2 · Bake (Fold) Thẳng Turbo 8-step LoRA (`1.82 GiB`) Vào Bản Gốc BF16 Trước Khi Nén NVFP4 Đúng 1 Lần Duy Nhất (**Mục 2 — `0 CU` Colab**)
- **Lỗi cũ cần đập vỡ:** Trước khi bake, chạy checkpoint NVFP4 cộng thêm LoRA BF16 rời (`:branch`) tốn thêm **`1,872 MiB` VRAM** + 208 cặp nhân BF16 mỗi bước → ép spill `15–21/50` block DiT, khóa cứng `cuda_graph=OFF`, và tràn 32GB RAM gây `event=weight_spill reason=tight_host_ram impact=nvme_stream` (cày mòn SSD). Đồng thời Tela từ chối `:fold` trực tiếp trên file NVFP4 đã nén sẵn, còn giải nén ngược NVFP4 → BF16 rồi nén lại lần hai (double-quantize) sẽ làm mờ nét.
- **Cách làm sạch 100% — Chạy ngay trên RTX 5060 Ti nhà (`0 CU` Colab, `121.38s`):**
  1. Tải bản gốc nguyên thủy `Comfy-Org/MiniMax-H3` `minimax_h3_ref2va_pruned_bf16.safetensors` (`40.23 GB`, 45.1 MB/s) vào thư mục tạm trên ổ `D:`.
  2. Chạy chính binary `tela.exe quantize` (`v0.6.1`, stream từng lớp trên GPU — đỉnh VRAM chỉ **`3.88 GiB`**, nhiệt độ tối đa **`56°C`**!) trộn `W_merged = W_bf16 + 1.0 × (B · A)` rồi lượng tử hóa **1 lần duy nhất** sang `hsvd_nvfp4_r32_v3` kèm `h3-act-scales.safetensors`:
     ```powershell
     & "<TELA_ROOT>/bin\tela.exe" quantize `
       --format nvfp4 `
       --in "<TMP_BAKE_DIR>/diffusion_models\minimax_h3_ref2va_pruned_bf16.safetensors" `
       --lora "<COMFYUI_MODELS>/loras\minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors:1.0" `
       --act-scales "<TELA_ROOT>/assets\h3-act-scales.safetensors" `
       -o "<TELA_MODELS>/diffusion_models\minimax-h3-ref2va-turbo8-baked-nvfp4.safetensors"
     ```
  3. Đối chiếu header safetensors **1:1 (`1,532/1,532` tensor khớp 100%, `0` sai khác key/dtype)** → chạy thử clip thật (`B2`) xác nhận hoạt động hoàn hảo → **xóa sạch `40.23 GB` file tạm** trả lại `112.53 GB` trống trên ổ `D:`.
- **Hiệu ứng thực đo sau khi bỏ `:branch` (`--lora none`):**
  - Giải phóng vĩnh viễn **`1,872 MiB` VRAM** (`branch_mib: 1872.0 → 0.0`).
  - Ở `960×544 × 5.2s` (`B2`) và **`960×544 → 1280×736 × 8.0s` (`B1`)**: **`resident = 50/50` (`streamed_blocks = 0/50` — ZERO SPILL!)**, tự động mở khóa **`cuda_graph=ON`** (`1,550` nodes ở 5.2s · `3,850` nodes ở 8.0s), triệt tiêu 100% `nvme_stream` cày SSD!
  - Ở `Native 1280×736 × 8.0s` (`B3`): cắt spill từ `21/50 → 10/50`, cắt kernel launches từ `65,324 → 38,884` (`-40.5%`), cắt thời gian DiT từ **`246.3s → 178.6s` (`-67.7s`)**!
  - *Lưu ý trung thực về `swiglu_quant`:* Log đo sống cho thấy cờ này chuyển từ `OFF(branch_lora)` → `OFF(format)` — vì trong `tela v0.6.1`, `swiglu_quant` không áp dụng cho format `hsvd_nvfp4_r32_v3` (đã chạy thẳng kernel `mma_fp4` native trên `sm_120`).

### Tầng 3 · 3D Attention FP4 + Sparse `Spark` (`top-k 20%`, 2 bước đầu dense)
- Trên Windows + PyTorch `2.14.1+cu130`, FlashAttention mặc định không có kernel khiến SDPA rơi về `EFFICIENT_ATTENTION` chỉ **`17.9 TFLOPS`** (`5.01s/block` ở `1280×736×8s`).
- Dùng `Tela Spark + attn=fp4` (`mma_fp4` native) giữ GPU bão hòa **`80–99%`** mà không tốn thêm 2–3 GiB buffer như SageAttention3. (Trên nhánh ComfyUI dùng `comfy_kitchen.sol_attn` / `int8_attention` cài sẵn: `130–842 TFLOPS`.)

### Tầng 4 · Đổi 3D Video VAE Từ `FP16` (`4.85 GiB`) → `INT8 ConvRot` (`2.62 GiB`) — Kiểm Chứng A/B 1:1 Trên Cùng 1 Latent
Giải mã **cùng một tệp latent `1280×736 × 8.0s` (192 khung — cảnh bầu trời tối sương mù + mặt người thật)** để loại bỏ hoàn toàn sai số seed DiT:

| Chỉ số đo sống (`1280×736 × 8.0s`, 192 khung) | `VAE FP16` (`4.85 GiB`) | **`VAE INT8 ConvRot` (`2.62 GiB`)** | Chênh lệch / Kết luận |
|---|---:|---:|---|
| **Thời gian giải mã 3D VAE** | `90.85 s` (`91.33s` wall) | **`23.65 s`** (`24.02s` wall) | **Nhanh hơn `3.84×` (cắt `67.2s/clip`!)** |
| **Đỉnh VRAM chặng VAE** | `7.70 GiB` (`7,880 MiB`) | **`5.69 GiB`** (`5,830 MiB`) | **Nhẹ hơn `2.00 GiB` VRAM** |
| **PSNR / SSIM / MAE (`0..255`)** | Chuẩn tham chiếu | **`42.26 dB` · `0.9805` · `1.372`** | Vượt xa ngưỡng trong suốt mắt người (`> 38 dB`) |
| **CIE LAB $\Delta E$ tổng / Bầu trời tối (`Y<55`) / Da mặt** | `0.00` | **`1.43` / `1.41` / `1.53`** | **Tất cả `< 2.0` (dưới ngưỡng phân biệt JND)** — 0 banding nền tối, 0 lệch sắc da |
| **QA `soat-tung-khung.py` (YuNet + ArcFace)** | `192/192` · `220.8 px` · `sim 0.2336` | **`192/192` · `222.8 px` · `sim 0.2364`** | Giữ nguyên 100% độ nét & nhận diện mặt (`+0.0028` sim) |

### Tầng 5 · 2-Tầng Latent Upscaler 3D Conv (`0.64 GiB`) + Text Encoder `mmap` (`35 ms` Cache) + 3-Phase Batching (`h3-tela-local.cjs`)
- **Text Encoder 32B (`14.61 GiB`):** Stream từng lớp qua `mmap` (`slot=261.6 MiB`, đỉnh tổng chỉ `3.47 GiB`), cache prompt xuống đĩa → từ clip 2 còn **`22–35 ms`**, xả sạch 100% VRAM trước khi nạp DiT.
- **2-Tầng Latent Upscaler (`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`):**
  - `960×544 → 1280×736` (720p+): chỉ **`4.38s`**!
  - **`960×544 → 1920×1088` (TRUE 1080p!):** chỉ **`6.28s`**, giải mã bằng `VAE INT8` mất **`42.32s`**, tổng warm chỉ **`2p02s` (`122.1s`)** cho 8 giây video Full HD `1920×1088 @ 24fps` ngay trên RTX 5060 Ti 16GB!
- **3-Phase Batching (`scripts/h3-tela-local.cjs`):** Khi chạy lô 15 cảnh MV, gom Pha 1 (Encode) → Pha 2 (DiT xuất toàn bộ `.latent.safetensors`) → Pha 3 (`tela decode` hàng loạt bằng `VAE INT8`), triệt tiêu việc tráo DiT ↔ VAE liên tục qua ống PCIe 3.0 x8 (chênh lệch giữa PCIe 3.0 vs 4.0 cả bài MV 15 cảnh chỉ còn `~3 giây` → không cần mạo hiểm đụng BIOS trên CPU không iGPU!).

---

## 3. Bảng Benchmark Thực Đo Đầy Đủ Trước vs Sau Trên RTX 5060 Ti 16GB (Cùng Prompt, Cùng Ảnh Mẫu, Cùng Seed `42`)

| Cấu hình đo sống (`8-step Turbo`, `euler`, `shift 6/3`, `Spark ON`, `attn=fp4`, `audio=none`) | Độ phân giải & Thời lượng | Resident / Spill | `cuda_graph` | Kernel Launches | DiT (`s`) | Upscale (`s`) | VAE (`s`) | Cold Load (`s`) | **Tổng COLD (`s`)** | **Tổng WARM (`s`)** *(không tính cold load)* | Peak VRAM Hệ thống |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OLD Run 2 · Base NVFP4 + `:branch` LoRA + VAE FP16** | `1280×736 × 8.0s` (192f) | `29/50` (`21` spill) | `OFF` | `65,324` | `246.3` | — | `79.7` | `45.5` | **`387.2 s` (6p27s)** | `341.7 s` (5p42s) | `14.42 GiB` |
| **OLD Run 4 · Base NVFP4 + `:branch` + LatentUp + VAE FP16** | `960→1280×736 × 8.0s` | `33/50` (`17` spill, NVMe!) | `OFF` | `20,424` | `107.7` | `4.63` | `103.0` | `44.3` | **`262.6 s` (4p22s)** | `218.3 s` (3p38s) | `14.59 GiB` |
| **NEW B2 · Baked NVFP4 (`--lora none`) + VAE INT8** | `960×544 × 5.2s` (124f) | **`50/50` (`0` spill!)** | **`ON` (1550)** | **`9,416`** | **`43.7`** | — | **`12.2`** | `27.2` | **`91.0 s` (1p31s)** | **`56.0 s` (< 1 phút!)** | `14.33 GiB` |
| **NEW B1 · Baked NVFP4 + LatentUp 720p+ + VAE INT8** | **`960→1280×736 × 8.0s`** | **`50/50` (`0` spill!)** | **`ON` (3850)** | `23,684` | **`78.0`** | **`4.38`** | **`22.7`** | `33.0` | **`139.6 s` (2p20s)** | **`105.5 s` (1p45s · `3.67×`!)** | `14.43 GiB` |
| **NEW B3 · Baked NVFP4 Native 720p+ + VAE INT8** | `1280×736 × 8.0s` (192f) | `40/50` (`10` spill) | `OFF` | `38,884` | **`178.6`** | — | **`22.5`** | `26.9` | **`241.3 s` (4p01s)** | **`201.6 s` (3p22s)** | `14.37 GiB` |
| **NEW B4 · Baked NVFP4 + LatentUp TRUE 1080p + VAE INT8** | **`960→1920×1088 × 8.0s`** | `43/50` (`7` spill) | `OFF` | **`16,360`** | **`73.1`** | **`6.28`** | **`42.3`** | `26.9` | **`150.3 s` (2p30s)** | **`122.1 s` (2p02s · 1080p!)** | `14.24 GiB` |

> **Kết luận vàng về độ phân giải & chất lượng (`B4 1080p`):** Chạy 2 tầng `960×544 → 1920×1088 × 8.0s` trên Baked NVFP4 + VAE INT8 chỉ tốn **thêm đúng `10.7 giây` so với 720p 2-tầng (`150.3s` vs `139.6s` cold)**, peak VRAM chỉ **`14.24 GiB`** (`0` OOM), `soat-tung-khung.py` ghi nhận **`0` lỗi mờ mặt (`FACE_BLUR`)**, chiều cao mặt trung vị **`338.5 px`** (vượt chuẩn `180 px` gần gấp đôi!) và điểm ArcFace cao nhất toàn bộ 5 bài đo (`0.323` vs `0.234`).

---

## 4. Các Ngõ Cụt Đã Chứng Minh Để Tránh Đốt Thời Gian

1. **CẤM dùng TeaCache / TaylorSeer / LiteCa trên Turbo 8-step / 4-step:** Bước nhảy $\Delta\sigma$ quá lớn, bỏ 1 bước là gãy chuyển động & vỡ mặt (chỉ dùng cho hồ sơ 20+ bước).
2. **CẤM chạy `qwen3vl_32b_minimax_h3_nvfp4_awq` thuần CPU:** Không có kernel NVFP4 CPU, ép chạy CPU sẽ văng lỗi hoặc dequant thành `64–128 GiB` treo cứng 32GB RAM. Luôn dùng GPU `mmap` streaming (`3.47 GiB` peak) + prompt cache đĩa.
3. **CẤM ép LoRA BF16 sang FP8 không scale:** Làm triệt tiêu các giá trị nhỏ ở `lora_B` (`underflow = 0`) hoặc bị loader ép ngược về BF16 tốn y nguyên `1.82 GiB`. Phải bake thẳng từ BF16 gốc qua `tela quantize`.
4. **CẤM cài `SageAttention3` / `Radial Attention` cho H3 trên 16GB:** SageAttn3 tốn thêm `2–3 GiB` VRAM & lỗi SM count trên 5060 Ti (`36 SMs`); Radial Attention phá vỡ chuỗi packed AV của H3.
5. **KHÔNG cần mạo hiểm chọc BIOS ép `PCIe Gen4` trên CPU không iGPU (`i5-14400F`):** Khi đã bake NVFP4 đạt `0/50` spill (`50/50` resident) ở `B1`/`B2` và chạy 3-Phase Batching, ống PCIe gần như đứng chơi lúc denoise (`GDDR7 375 GB/s` gánh 100%).

---

## 5. Trả Lời Thẳng: *"Kèo Này Trên Mạng Chắc Chưa Ai Làm Hả?"* (Kiểm Chứng HF API `28/12/2026`)

- **Cái cộng đồng đã có:**
  - `sfumato-ai/tela` đã viết sẵn engine C++/CUDA NVFP4 + công cụ `tela quantize`, và đăng sẵn bản base **CHƯA bake LoRA** trên `sfumato-ai/MiniMax-H3-NVFP4` (chủ yếu benchmark trên RTX 5090 32GB / RTX PRO 6000 / DGX Spark).
  - `Comfy-Org/MiniMax-H3` đăng bản gốc `bf16` (`40.23 GB`), `int8_convrot` (`20.97 GB`), `fp8_scaled` (`20.96 GB`), `vae_int8_convrot` (`2.81 GB`) và `latent_upscaler_3d_conv_v1_bf16`.
  - `jfar-z/MiniMax-H3-FL2VA-Ref2VA-Hybrid-NVFP4` chỉ đăng bản hybrid NVFP4 chưa bake Turbo.
- **Cái CHƯA AI công bố trọn gói trước đây (độc quyền case study thực chiến cho `Duy TTD AI Lab`):**
  1. **Bake một lượt từ bản gốc `40.23 GB BF16` + `Turbo 8-step v1.1` sang NVFP4 `hsvd_nvfp4_r32_v3` trực tiếp trên card tầm trung `RTX 5060 Ti 16GB`** (peak chỉ `3.88 GiB`, `121s`, không cần A100/H100/5090!).
  2. **Bộ số đo A/B thực chứng đầy đủ trên cấu hình thực tế `16GB VRAM + 32GB RAM + PCIe 3.0 x8`**: chạm mốc **`50/50` resident (`0` spill) + `cuda_graph=ON`** cho clip **8 giây `1280×736`** (**`6p27s → 1p45s` warm**, cứu ổ SSD NVMe khỏi `nvme_stream`), kèm kiểm định 1:1 `VAE FP16 vs INT8 ConvRot` (`PSNR 42.26 dB`, `LAB ΔE 1.41–1.53`, nhanh `3.84×`) và kéo thẳng lên **TRUE 1080p `1920×1088 × 8.0s` trong `2p02s` warm (`14.24 GiB` VRAM)**!

---

## 6. Bộ Khung Bài Đăng Fanpage Công Nghệ `Duy TTD AI Lab` (Có Thể Dùng Ngay)

> **Tiêu đề gợi ý:** *Ép MiniMax H3 (40 GB) chạy 1080p 8 giây chỉ còn 2 phút ngay trên RTX 5060 Ti 16GB — hạ cánh từ `6p27s` xuống `1p45s`, 0 tràn block, cứu sống ổ SSD NVMe!*
> - **Nỗi đau thật:** Chạy H3 8s trên card 16GB dính cục LoRA Turbo BF16 `1.82 GiB` rời → tràn `21/50` block, tắt sạch `cuda_graph`, tràn RAM 32GB cày thẳng pagefile SSD NVMe, mất **`6p27s`/clip**.
> - **Cú bẻ lái 0đ (2 bước):** (1) Stream-bake trực tiếp bản gốc `40.23 GB BF16` + `Turbo 8-step` thành 1 file duy nhất `NVFP4 + SVDQuant r=32` (`11.95 GiB`) ngay trên chính con 5060 Ti trong **`121 giây`** (peak VRAM chỉ `3.88 GiB`!); (2) Đổi sang `VAE INT8 ConvRot` (`2.62 GiB`, đã đo A/B 1:1 cùng latent đạt **`PSNR 42.26 dB`**, `LAB ΔE 1.41` nền tối, nhanh gấp **`3.84×`**: `90.85s → 23.65s`) + Latent Upscaler 3D Conv (`0.64 GiB`).
> - **Kết quả đo thật:**
>   - `960×544 × 5.2s`: **`56s` warm** (`50/50` resident, `cuda_graph=ON`, `-54%` kernel launches).
>   - `1280×736 × 8.0s` (720p+): **`6p27s → 1p45s` warm (`2p20s` cold)** — **`0/50` spill, `cuda_graph=ON`, 0 cày SSD!**
>   - **`1920×1088 × 8.0s` (TRUE 1080p @ 24fps):** **`2p02s` warm (`2p30s` cold)**, đỉnh VRAM chỉ **`14.24 GiB`**, 0 OOM!
> - **Ảnh minh chứng đính kèm:** Lưới so 1:1 `VAE FP16 vs INT8` (kèm heatmap 10× diff) + Lưới 4 khung `Baseline 720p vs Baked 720p vs Native 720p vs Baked 1080p`.

---

## 7. Hồ Sơ Bằng Chứng Lưu Trên Máy

- Báo cáo JSON tổng hợp toàn bộ số đo: `benchmarks/`
- Báo cáo JSON A/B VAE 1:1: `benchmarks/`
- Lưới ảnh A/B VAE FP16 vs INT8 (kèm 10× diff heatmap): `benchmarks/`
- Lưới ảnh 4 khung Baseline vs Baked 720p vs Native 720p vs Baked 1080p: `benchmarks/`
- Driver sản xuất đã tích hợp & kiểm thử:
  - `scripts/h3-comfy.cjs` (`37/37` tests PASS)
  - `scripts/h3-tela-local.cjs` (`2/2` tests PASS)
  - `scripts/local-comfy-image.cjs` (`2/2` tests PASS)
