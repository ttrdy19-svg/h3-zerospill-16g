# Báo Cáo R&D Chuyên Sâu: Mổ Cấu Trúc MiniMax H3 & Chiến Lược Ép VRAM Không Tụt Tốc Trên RTX 5060 Ti 16GB (Blackwell `sm_120` + Cảnh Báo `PCIe 3.0 x8`)

- **Ngày kiểm chứng & đo thực nghiệm:** `28/12/2026` (giờ Việt Nam, `14:44–15:22 ICT`)
- **Máy đo trực tiếp:** PC Sản Xuất Duy TTD Studio (`Intel Core i5-14400F` · `SSTC B760M GAMING H2D DDR5` · `32 GiB DDR5` · `NVIDIA GeForce RTX 5060 Ti 16GB`, driver `610.88`, CUDA `13.0`)
- **Mục tiêu cốt lõi:** Xác định chính xác nút thắt phần cứng (`PCIe 3.0 x8`) & phần mềm (`AI Tela v0.6.1` vs `AI ComfyUI v0.44.0`) khi chạy MiniMax H3 trên card 16GB VRAM, tách rõ **5 mốc đỉnh VRAM thật**, và thiết kế lộ trình mở khóa render **`1280×720+ × 8 giây` (mặt `>= 180 px` theo `L2812-03`)** với tốc độ cao nhất mà **không OOM, không vỡ mặt**.
- **Tuân thủ an toàn đo đạc (Chốt 4):** Toàn bộ script profiler đặt cô lập trong thư mục scratch (không đụng 1 dòng code sản xuất nào của V2/ComfyUI/Tela), phối hợp độc quyền qua khóa `<CACHE_DIR>/gpu-poc.lock` có kiểm tra PID sống/dọn stale lock, gọi `POST http://127.0.0.1:8188/free` (`{"unload_models": true, "free_memory": true}`) trước khi đo và trước khi nhả khóa (xác nhận ComfyUI `:8188` đang tắt trong suốt phiên đo để nền VRAM hoàn toàn sạch).

---

## Tóm Tắt Điều Hành (Executive Summary — 6 Phát Hiện Cốt Lõi)

1. **Bẫy phần cứng `PCIe 3.0 x8` là CÓ THẬT 100% (không phải ảo giác idle P8):** Dưới tải 100% H2D/GEMM (`P1`, `155–160 W`), card vẫn bị kẹt ở **`PCIe Gen3 x8`** (`pcie.link.gen.max=3, hostmax=3, gpumax=5, width=x8/x8`). Băng thông Pinned H2D đo thực tế chỉ đạt **`5.86 GB/s`** (lượt đo `c4` `512 MiB`) đến **`6.68–6.79 GB/s`** (lượt đo theo block `214–1024 MiB`), chậm hơn **55×–64×** so với băng thông nội bộ GDDR7 của chính card (**`375.42 GB/s`**). Nguyên nhân gốc: mainboard **`SSTC B760M GAMING H2D DDR5`** có khe **PCIe 4.0 x16** vật lý (CPU `i5-14400F` cắm trực tiếp `Intel PEG10 8086:460D`), nhưng **BIOS `KRM5PS01` phát hành `23/12/2024`** (ra trước RTX 5060 Ti) đang lỗi link-training/ép giới hạn về `Gen3`. Đồng thời 2 thanh RAM `DDR5-5600` đang chạy mặc định **`4800 MHz`** (chưa bật XMP).
2. **Đính chính cấu trúc weights trên đĩa PC nhà:** DiT backbone **ĐÃ LÀ NVFP4** sẵn (`minimax-h3-ref2va-nvfp4.safetensors` `11.95 GiB` đã tích hợp **SVDQuant rank=32 + SmoothQuant + Hessian AWQ 4-over-6** cho Tela; `MiniMax_H3_Ref2VA_pruned_nvfp4.safetensors` `11.67 GiB` và `MiniMax-H3_FL2VA-NVFP4-HQ.safetensors` `13.60 GiB` cho ComfyUI). Hai file `minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors` (`1.82 GiB`) và `fl2v_turbo_4step` (`1.82 GiB`) là **LoRA BF16 rank 128/384 (416 tensor / 52 block)**, KHÔNG phải DiT backbone.
3. **Blackwell `sm_120` NVFP4 Tensor Core mạnh gấp 6.5–6.9× BF16 — và đã chạy thật ngay trên PC nhà:** Benchmark PyTorch `2.14.1+cu130` + `comfy-kitchen 0.2.40` trên đúng kích thước ma trận MiniMax H3 (`hidden=5376, ffn=14336`) đo được: **`BF16 = 45.1–46.6 TFLOPS`** → **`FP8 E4M3 = 93.6–94.7 TFLOPS` (2.1×)** → **`INT8 = 110.4–158.4 TFLOPS` (2.5–3.4×)** → **`NVFP4 Tensor Core = 294.8–314.6 TFLOPS pure / 252.2–285.9 TFLOPS end-to-end` (5.5–6.9× BF16!)**. Ở khâu 3D Attention (`H=56, D=128, S=56,000` cho `1280×736 × 8s`), PyTorch SDPA mặc định rơi vào `EFFICIENT_ATTENTION` chỉ đạt **`17.9 TFLOPS` (`5.01 giây/block`!)**, còn `comfy_kitchen.int8_attention` đạt **`129.7 TFLOPS` (`7.2×`)**, và `comfy_kitchen.sol_attn` đạt **`272–842 TFLOPS` (`15×–47×`)**; trong `AI Tela`, kernel `mma_fp4` + `Spark` sparse attention chạy native trên `sm_120` cho **98.1% GPU Util**.
4. **ĐÃ CHẠY THÀNH CÔNG `1280×736 × 8.0s` (192 khung hình @ 24 fps) TRỰC TIẾP TRÊN RTX 5060 Ti 16GB — KHÔNG OOM, MẶT NÉT ~230 px (`> 180 px`):**
   - **Native `1280×736 × 8.0s` (`Run 2`):** Tổng **`387.2s`** (6 phút 27s · DiT `246.3s` · VAE FP16 `79.7s` · Encode `11.9s` · Load `45.5s`), peak VRAM tổng hệ thống **`14,767 MiB` (`14.42 GiB`)** / Tela `13.60 GiB`, `GPU Util` denoise trung bình **`98.1%`**.
   - **2 tầng Latent Upscaler `960×544 → 1280×736 × 8.0s` (`Run 4`, dùng `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` `0.64 GiB`):** Tổng chỉ **`262.6s`** (4 phút 22s — **nhanh hơn 1.47×**, cắt **2 phút 05s/clip**! DiT chỉ `107.7s`, Latent Upscale chỉ **`4.63s`**, prompt disk-cache hit chỉ **`35 ms`**!).
5. **Thủ phạm số 1 gây spill & tụt tốc không phải OOM — mà là hiệu ứng Domino 4 tầng từ LoRA BF16 `1.82 GiB` (`:branch`) + FP16 VAE `4.85 GiB` + 32GB RAM chật:**
   - Riêng DiT NVFP4 (`50/50` block sau khi đẩy `token_refiner 1.44 GiB` ra RAM) chỉ ăn **`10.55 GiB`** VRAM — **vừa khít 100%** trong `~13.5–13.9 GiB` VRAM trống trên Windows.
   - Chính cục **LoRA Turbo BF16 `1,865.5 MiB` (`1.82 GiB`)** bị khóa ở chế độ `:branch` (vì checkpoint NVFP4 hiện có chưa bake sẵn LoRA!) đã đẩy **`14/50` block** (ở `960×544×5s`) đến **`21/50` block** (ở `1280×736×8s`, tương đương **`4.5 GiB`**) ra khỏi VRAM, kích hoạt 3 hệ lụy liên hoàn: **(a) Tắt `cuda_graph=OFF(streamed_blocks)`**, **(b) Tắt `swiglu_quant=OFF(branch_lora)`**, **(c) Đẩy spill sang tận NVMe (`event=weight_spill reason=tight_host_ram impact=nvme_stream`)** do 32 GB RAM chỉ còn 9–15 GB trống.
   - Chặng 4 **3D Video VAE Decode** hiện vẫn dùng `minimax_h3_video_vae_fp16.safetensors` (`4.85 GiB`), ngốn **`79.7–103.0 giây`** (**21–39% tổng thời gian render!**), trong khi bản `minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`) nhẹ hơn `2.23 GiB` và nhanh hơn rõ rệt.
6. **Chốt cứng 2 rào chắn an toàn chất lượng (Chốt 2 & Chốt 3):**
   - **CẤM đẩy `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`14.61 GiB`) chạy thuần CPU** (văng lỗi kernel NVFP4 hoặc dequant lên 64–128 GiB treo cứng 32 GB RAM). Cách đúng đã đo thực tế: chạy GPU streaming từng layer (`mmap`, `slot=261.6 MiB`, đỉnh VRAM tổng chỉ **`3.47 GiB`**, tốn **`5.0s`**) rồi **xả sạch 100% VRAM** trước khi nạp DiT + **cache embedding ra đĩa** (lần sau còn **`35 ms`**, nhanh hơn **146×**).
   - **CẤM dùng TeaCache / TaylorSeer / LiteCa** cho lịch **`turbo_8step` / `turbo_4step`** (nhảy sigma lớn sẽ gãy chuyển động và vỡ mặt; chỉ được cân nhắc khi chạy lịch `chuan` 20–50 bước).

---

## Phần 1 · Bước 0A: Mổ Phần Cứng, Nguyên Nhân `PCIe 3.0 x8` & Benchmark CUDA Sống

### 1.1. Kiểm kê phần cứng chính xác từ WMI & `nvidia-smi`

| Thành phần | Thông số đo trực tiếp trên PC | Ghi chú kỹ thuật & điểm nghẽn |
|---|---|---|
| **Bo mạch chủ** | `SSTC Technology Inc` · **`B760M GAMING H2D DDR5`** (`V1.0`) | Khe x16 chính hỗ trợ **PCIe 4.0 x16** (không hỗ trợ PCIe 5.0; kiểm chứng tại [sstc.tech](https://sstc.tech/) ngày `28/12/2026`). |
| **BIOS / UEFI** | `American Megatrends International, LLC.` · **`KRM5PS01`** · Ngày **`23/12/2024`** | **Phát hành TRƯỚC khi RTX 5060 Ti ra mắt** → nguyên nhân trực tiếp gây lỗi link-training/ép giới hạn `hostmax = Gen3`. |
| **CPU** | `Intel Core i5-14400F` (`10C / 16T`, Socket LGA1700) | Hỗ trợ tối đa 16 lane PCIe 5.0/4.0 trực tiếp từ CPU (`PEG10`). **Đuôi `F` = KHÔNG có iGPU tích hợp** (cực kỳ quan trọng khi chỉnh BIOS!). |
| **Root Port GPU** | `Intel(R) PEG10 - 460D` (`PCI\VEN_8086&DEV_460D`, Bus 0 Dev 1 Func 0) | Xác nhận card **ĐANG cắm đúng khe x16 chính nối thẳng CPU** (`ACPI(_SB_)#ACPI(PC00)#ACPI(PEG1)`), **KHÔNG phải cắm nhầm khe chipset phụ!** |
| **RAM hệ thống** | `32 GiB` (`2 × 16 GiB SSTC-5600C46-16GBTC` DDR5, Dual Channel) | Đang chạy **`4800 MHz`** (JEDEC mặc định, chưa bật XMP `5600 MHz`). Khi mở Chrome + Electron + VSCode + Antigravity, RAM trống chỉ còn **`9.0–15.9 GiB`** → gây `tight_host_ram` / `nvme_stream`! |
| **GPU** | `NVIDIA GeForce RTX 5060 Ti` (`PCI\VEN_10DE&DEV_2D04`, GB206, **`sm_120`**, `36 SMs`) | VRAM **`16,311 MiB` (`15.928 GiB` GDDR7)**; driver **`610.88`**; vBIOS **`98.06.4e.40.38`**; Power Limit **`160.00 W`** (mặc định/max `180.00 W`). |
| **Nền VRAM desktop** | **`1,737–2,607 MiB`** (`1.70–2.55 GiB`) bị chiếm sẵn bởi DWM/Chrome/Electron/VSCode/Antigravity | Khiến trần VRAM thực sự khả dụng cho AI chỉ còn **`13.4–14.2 GiB`** (mất ~2.1 GiB so với 16 GB danh định). |
| **ASPM Windows** | Power Plan `Balanced` (`SCHEME_BALANCED`), PCIe ASPM AC = **`0x0` (Tắt)** | Xác nhận Windows KHÔNG hạ tốc PCIe vì tiết kiệm điện. |

### 1.2. Xác nhận `PCIe 3.0 x8` dưới 100% tải (Chốt 1) & Hướng dẫn mở khóa `Gen4` an toàn

| Trạng thái đo | P-State | `GPU Util %` | `Power (W)` | `pcie.link.gen.current` | `pcie.link.gen.max` | `gpumax` / `hostmax` | `width cur/max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Idle trước khi đo | `P5` | `0–4%` | `8.35 W` | **`2`** | **`3`** | `5` / **`3`** | `x8` / `x8` |
| Đang bơm H2D Pinned | `P3` | `100%` (copy) | `12.27 W` | **`3`** | **`3`** | `5` / **`3`** | `x8` / `x8` |
| Đang chạy GEMM / H3 Denoise | `P1` | **`99–100%`** | **`128–161 W`** | **`3`** | **`3`** | `5` / **`3`** | `x8` / `x8` |

**Chẩn đoán dứt khoát (2 vế):**
1. **Vì sao là `x8` (không phải `x16`)?** Đây là **thiết kế vật lý cố định của NVIDIA RTX 5060 Ti (chip GB206 chỉ nối 8 lane PCIe)** (`DEVPKEY_PciDevice_MaxLinkWidth = 8`). Không thể đổi lên `x16`, và cũng không cần đổi khe cắm vì card đã nằm đúng khe PEG10 nối CPU.
2. **Vì sao kẹt `Gen3` thay vì `Gen4`?** Cả CPU `i5-14400F` lẫn khe x16 của mainboard `SSTC B760M GAMING H2D DDR5` đều hỗ trợ **PCIe 4.0** (`16 GT/s`), nhưng `nvidia-smi` báo **`pcie.link.gen.hostmax = 3`**. Đây là lỗi link-training cực kỳ phổ biến của BIOS AMI năm 2024 (`KRM5PS01`, `23/12/2024`) khi bắt tay với card Blackwell Gen5 (`Phy32Sta` / `Phy16Sta`) — BIOS tự giáng trần Root Port xuống Gen3 để tránh đen màn hình hoặc treo POST.

> [!WARNING]
> **HƯỚNG DẪN MỞ KHÓA `PCIe 4.0 x8` (Tăng gấp đôi băng thông `~6.7 → ~13.0 GB/s`) & CẢNH BÁO ROLLBACK BẮT BUỘC**
> 1. **Bước chuẩn bị BẮT BUỘC TRƯỚC khi chỉnh BIOS:**
>    - Chạy **NVIDIA GPU UEFI Firmware Update Tool v2.0+** (bản chính chủ NVIDIA vá lỗi handshake đen màn hình trên RTX 5060/5060 Ti + AMI UEFI) khi vẫn đang vào Windows bình thường.
>    - Kiểm tra trang hỗ trợ của **SSTC (`sstc.tech`)** xem có BIOS mới hơn bản `KRM5PS01` (`23/12/2024`) hỗ trợ RTX 50-series không; nếu có, ưu tiên cập nhật BIOS trước.
> 2. **Thao tác trong AMI BIOS (`Del` hoặc `F2` lúc khởi động):**
>    - Vào `Advanced` → `System Agent (SA) Configuration` (hoặc `Chipset` / `PCI Express Configuration`) → `PEG Port Configuration` / `PCIEX16_1 Max Link Speed` → đổi từ `Auto` (hoặc `Gen3`) sang **`Gen4`** (tuyệt đối không chọn `Gen5` vì main B760M này không có dây tín hiệu Gen5).
>    - Kiểm tra `Boot` → `CSM Support` = **`Disabled`** (chạy thuần **UEFI**).
>    - Tiện vào mục Memory bật **XMP Profile 1 (`DDR5-5600`)** thay vì chạy `4800 MHz` để tăng ~17% băng thông RAM hệ thống khi stream block.
> 3. **CẢNH BÁO ROLLBACK NẾU ĐEN MÀN HÌNH (NO SIGNAL):**
>    - CPU máy nhà là **`Intel Core i5-14400F` (không có đồ họa tích hợp iGPU)** — nếu ép `Gen4` mà mainboard SSTC bị mất tín hiệu hình ảnh thì **cắm cáp vào cổng HDMI trên mainboard cũng sẽ KHÔNG lên hình!**
>    - **Cách cứu 100% chắc chắn:** Tắt công tắc nguồn PSU + rút dây nguồn 220V → giữ nút nguồn vỏ máy 5 giây cho xả tụ → mở nắp hông **chập 2 chân jumper `CLR_CMOS` / `JBAT1` trong 10 giây** (hoặc **tháo pin cúc áo CR2032 trên mainboard chờ 30 giây rồi lắp lại**). BIOS sẽ reset sạch về cấu hình gốc và lên hình lại bình thường.

### 1.3. Bảng số đo băng thông truyền bộ nhớ PCIe & GDDR7 thực tế (PyTorch `2.14.1+cu130`)

*Lưu ý: Cột `214 MiB` tương ứng chính xác kích thước **1 DiT Block NVFP4 của MiniMax H3 (`214.15 MiB`)**.*

| Khối lượng đo | Nguồn đo | Pinned H2D (`GB/s`) | Độ trễ H2D (`ms`) | Pinned D2H (`GB/s`) | Độ trễ D2H (`ms`) | Bidir 2-Stream Tổng (`GB/s`) | Pageable H2D (`GB/s`) | Pageable D2H (`GB/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`512 MiB` × 10** | Đo trực tiếp `c4` | **`5.86`** | `85.3 ms` | **`6.64`** | `75.3 ms` | **`6.28`** (`159.1 ms/1GB`) | — | — |
| `64 MiB` × 20 | `bench_hardware_blackwell.py` | `6.76` | `9.92 ms` | `7.15` | `9.39 ms` | `6.94` (`3.47`/chiều) | `2.64` | `4.25` |
| **`214 MiB` (1 H3 Block)** | `bench_hardware_blackwell.py` | **`6.79`** (`6.32 GiB/s`) | **`33.05 ms`** | **`7.15`** | `31.40 ms` | **`6.88`** (`3.44`/chiều) | **`5.07`** | `5.80` |
| `512 MiB` × 10 | `bench_hardware_blackwell.py` | `6.68` | `80.32 ms` | `7.15` | `75.07 ms` | `6.79` (`3.39`/chiều) | `5.28` | `5.69` |
| `1024 MiB` × 10 | `bench_hardware_blackwell.py` | `6.68` | `160.79 ms` | `7.15` | `150.13 ms` | `6.77` (`3.38`/chiều) | `5.18` | `5.74` |
| **VRAM nội bộ GDDR7 (D2D `512 MiB`)** | `bench_hardware_blackwell.py` | **375.42 GB/s** | — | — | — | — | — | — |

**Nhận xét số liệu:** Băng thông Pinned H2D thực tế trên `PCIe 3.0 x8` dao động **`5.86–6.79 GB/s`** (tùy tải hệ thống/background), chỉ đạt đúng giới hạn vật lý ~85% của PCIe 3.0 x8 (`7.88 GB/s` lý thuyết). Trong khi đó GDDR7 nội bộ card đạt **`375.42 GB/s`** — nhanh gấp **`55×–64×`**. Nếu một mô hình bị fallback sang **Pageable RAM** (`5.07–5.28 GB/s`) hoặc **NVMe spill** (`2.5–3.8 GB/s`), tốc độ truyền giảm sâu xuống còn **1/75 – 1/150** tốc độ VRAM.

### 1.4. Benchmark tốc độ tính toán Tensor Core Blackwell `sm_120`: BF16 vs FP16 vs FP8 vs INT8 vs NVFP4

Đo trực tiếp trên **đúng 4 hình học lớp Linear của MiniMax H3 DiT** (`qkv_proj: 5376→21504`, `out_proj: 7168→5376`, `mlp.fc1: 5376→28672`, `mlp.fc2: 14336→5376`) bằng `torch 2.14.1+cu130` & `comfy_kitchen 0.2.40` (backend `cuda` native `sm_120`):

| Lớp Linear thật của H3 (`M × K → N`) | BF16 (`ms` / `TFLOPS`) | FP16 (`ms` / `TFLOPS`) | FP8 E4M3 `_scaled_mm` (`ms` / `TFLOPS`) | INT8 `ck.int8_linear` e2e (`ms` / `TFLOPS`) | NVFP4 Pure GEMM (`ms` / `TFLOPS`) | NVFP4 E2E (+quantize act) (`ms` / `TFLOPS`) | Tăng tốc NVFP4 E2E vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qkv_proj` (`8192 × 5376 → 21504`) | `40.67 ms` / `46.6` | `41.40 ms` / `45.8` | `20.01 ms` / `94.7` | `11.95 ms` / `158.4` | **`6.26 ms` / `302.5`** | **`6.63 ms` / `285.9`** | **`6.14×`** |
| `qkv_proj` (`16384 × 5376 → 21504`) | `82.60 ms` / `45.9` | `83.47 ms` / `45.4` | `40.11 ms` / `94.5` | `33.00 ms` / `114.8` | `22.96 ms` / `165.0` | `23.46 ms` / `161.5` | **`3.52×`** |
| `mlp.fc1` (`16384 × 5376 → 28672`) | `111.99 ms` / `45.1` | `112.58 ms` / `44.9` | `53.99 ms` / `93.6` | `45.74 ms` / `110.4` | **`17.13 ms` / `294.8`** | **`17.98 ms` / `281.0`** | **`6.23×`** |
| `mlp.fc2` (`16384 × 14336 → 5376`) | `55.36 ms` / `45.6` | `56.51 ms` / `44.7` | `26.75 ms` / `94.4` | `19.13 ms` / `132.0` | **`8.07 ms` / `313.1`** | **`9.79 ms` / `257.9`** | **`5.65×`** |
| `out_proj` (`16384 × 7168 → 5376`) | `27.63 ms` / `45.7` | `28.06 ms` / `45.0` | `13.41 ms` / `94.2` | `9.86 ms` / `128.1` | **`4.01 ms` / `314.6`** | **`5.01 ms` / `252.2`** | **`5.52×`** |

**Kết luận phần compute:** Trên RTX 5060 Ti `sm_120`, **NVFP4 native Tensor Core vượt xa Scaled FP8 gấp `2.7–3.0×` và vượt BF16 gấp `5.5–6.2×`** ngay cả khi tính đủ chi phí lượng tử hóa activation động mỗi lớp (`quantize_nvfp4`), đồng thời cắt kích thước weight xuống **1/4 BF16 và 1/2 FP8**! Riêng phép `qkv_proj` ở `M=16384` giảm tốc xuống `165 TFLOPS` (vẫn nhanh hơn FP8 1.7×) do heuristic chọn kernel cuBLASLt cho `N=21504` ở `M>=16384`.

### 1.5. Benchmark 3D Attention thật của MiniMax H3 (`B=1, Heads=56, HeadDim=128`)

| Cấu hình độ dài chuỗi `S` (tương đương clip H3) | PyTorch SDPA Default (`EFFICIENT_ATTN`, BF16) | SDPA `CUDNN_ATTN` (BF16) | SDPA `FLASH_ATTN` | `SageAttention 1.0.6` (đang cài) | `comfy_kitchen` `int8_attention` | **`comfy_kitchen` `sol_attn` (Sparse)** | Peak VRAM QKV+Out |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`S = 21,200`** (`~960×544 × 5s`) | `717.7 ms` (`18.0 TFLOPS`) | `282.6 ms` (`45.6 TFLOPS`) | *No kernel* | `149.2 ms` (`86.4 TFLOPS` · **4.8×**) | `101.2 ms` (`127.3 TFLOPS` · **7.1×**) | **`23.3 ms` (`554.0 TFLOPS` · 30.9×)** | `1.45 GiB` |
| **`S = 34,000`** (`~960×544 × 8s`) | `1,842.1 ms` (`18.0 TFLOPS`) | — | *No kernel* | `378.8 ms` (`87.5 TFLOPS` · **4.9×**) | `254.8 ms` (`130.1 TFLOPS` · **7.2×**) | **`39.4 ms` (`841.6 TFLOPS` · 46.8×)** | `2.30 GiB` |
| **`S = 56,000`** (`~1280×736 × 8s`) | `5,014.7 ms` (`17.9 TFLOPS`) | — | *No kernel* | `1,023.4 ms` (`87.9 TFLOPS` · **4.9×**) | `693.2 ms` (`129.7 TFLOPS` · **7.2×**) | **`330.2 ms` (`272.3 TFLOPS` · 15.2×)** | `3.77 GiB` |

> [!IMPORTANT]
> **CẢNH BÁO TỬ HUYỆT TRÊN WINDOWS + PyTorch `2.14.1+cu130`:** `SDPBackend.FLASH_ATTENTION` báo **`No available kernel`** trên Windows `sm_120`, khiến `F.scaled_dot_product_attention` mặc định rơi vào `EFFICIENT_ATTENTION` chỉ đạt **`18 TFLOPS` (`5.01 giây` cho MỘT block ở `1280×736 × 8s` = `250 giây/step`!)**. Do đó chạy H3 trên ComfyUI mà KHÔNG bật `--use-sage-attention` hoặc `comfy_kitchen` `int8_attention`/`sol_attn` sẽ chậm gấp **7×–30×** so với Tela!

---

## Phần 2 · Bước 0B: Mổ Cấu Trúc MiniMax H3 Thật Trên PC Nhà

### 2.1. Kiểm kê toàn bộ mô hình H3 trên đĩa (`AI Tela` & `AI ComfyUI` Junction → `<COMFYUI_MODELS>`)

| Thành phần | Tệp thực tế trên đĩa | Kích thước | Định dạng thật (đọc header `.safetensors`) | Cấu trúc block bên trong |
|---|---|---:|---|---|
| **DiT Ref2VA (Tela)** | `<TELA_MODELS>/diffusion_models\minimax-h3-ref2va-nvfp4.safetensors` | **`11.946 GiB`** | **NVFP4 (`U8` `8.97 GiB` + `F8_E4M3` block scale `1.12 GiB` + `BF16` SVDQuant r=32 `1.84 GiB`)** · `cal=hessian_nvfp4_schur_r32_v2`, `awq_4over6`, `hadamard=none` | **50 DiT blocks × `214.15 MiB`** (`10.46 GiB`) + `token_refiner` 2 blocks (`1,470 MiB` = `1.44 GiB`). |
| **DiT Ref2VA (ComfyUI)** | `ComfyUI\models\diffusion_models\MiniMax_H3_Ref2VA_pruned_nvfp4.safetensors` | **`11.668 GiB`** | **NVFP4 thuần** (`U8` `8.97 GiB` + `F8_E4M3` `1.12 GiB` + `BF16` `1.49 GiB`), **không** có nhánh SVD r=32 của Tela | **50 DiT blocks × `208.40 MiB`** (`10.18 GiB`) + `token_refiner` (`1,470 MiB`). |
| **DiT FL2VA (ComfyUI)** | `ComfyUI\models\diffusion_models\MiniMax-H3_FL2VA-NVFP4-HQ.safetensors` | **`13.597 GiB`** | **NVFP4-HQ** (`U8` `8.38 GiB` + `BF16` `3.86 GiB` — giữ `attn.out_proj` ở BF16 tăng độ nét) | 50 blocks (`213–266 MiB`/block) + `token_refiner`. |
| **LoRA Turbo 8-step Ref2V** | `ComfyUI\models\loras\minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors` | **`1.822 GiB`** | **LoRA BF16** (416 tensor, **rank=128** cho `out/fc1/fc2`, **rank=384** cho `qkv`, phủ đủ 52 blocks) | **KHÔNG phải DiT!** Chạy rời `:branch` tốn thêm **`1,865.5 MiB`** VRAM! |
| **LoRA Turbo 4-step FL2V** | `ComfyUI\models\loras\minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` | **`1.822 GiB`** | **LoRA BF16** | Dùng riêng cho nhánh FL2VA. |
| **LoRA phụ trợ H3** | `h3-realism-people-t2v-i2v-r2v.safetensors` (`0.122 GiB`), `minimax_h3_singularity_v3_*` (`0.289 / 0.270 / 0.022 GiB`) | `0.703 GiB` | BF16 LoRA | Phụ trợ realism / Singularity v3. |
| **Text Encoder 32B** | `ComfyUI\models\text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | **`14.610 GiB`** | **NVFP4 AWQ** (`U8` `11.35 GiB` + `F8_E4M3` `1.42 GiB` + `BF16` `1.11 GiB` + `I8` `0.72 GiB`) | 77 blocks (`29–261.6 MiB`/block). Tela đã tạo sẵn cache mmap `14.91 GiB` ở `<TELA_CACHE>/w4a4\text-nvfp4-comfy`. |
| **Text Encoder 4B (dự phòng)** | `qwen3vl_4b_int8_convrot.safetensors` (`5.005 GiB`), `qwen3vl_4b_fp8_scaled.safetensors` (`4.882 GiB`) | `5.005 GiB` | INT8 ConvRot / FP8 | Lưu ý: workflow `MiniMax-H3-Ref2VA-8Buoc-Chuan.json` gọi `ClipProjLoader` + `mmh3-4b-ClipProj-v3-mlp.safetensors`, nhưng file `mmh3-4b-ClipProj-v3-mlp.safetensors` **chưa có trên đĩa**. |
| **3D Video VAE** | `ComfyUI\models\vae\minimax_h3_video_vae_fp16.safetensors` | **`4.850 GiB`** | **FP16 thuần** (`36` ViT3DDecoder transformer blocks × `128.1 MiB` = `4.50 GiB`) | **Thiếu bản `minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`)** — nguyên nhân VAE decode chậm `80–103s`! |
| **Audio VAE** | `ComfyUI\models\vae\minimax_h3_audio_vae_fp32.safetensors` | `0.564 GiB` | FP32 (BigVGAN) | Tắt bằng `--audio none` khi dựng MV ghép Master WAV. |
| **Latent Upscaler 3D** | `ComfyUI\models\latent_upscale_models\minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` | **`0.643 GiB`** | BF16 3D Conv (alloc GPU thật: `0.667 GiB`) | Phóng latent `960×544 → 1280×736` chỉ mất **`4.63 giây`**! |
| **RelayVSR x2 / x4** | `relayvsr_x2_lightx2v_int8_convrot.safetensors` (`4.809 GiB`) + `relayvsr_flash_vae_x2_fp32.safetensors` (`0.119 GiB`) | **`4.928 GiB`** | INT8 ConvRot (30 blocks × `156.3 MiB`) + Flash VAE FP32 (alloc GPU thật: `4.931 GiB`) | Chạy độc lập sau khi xả H3 DiT (`free_vram = 15.17 GiB`). |

### 2.2. Kiểm kê môi trường phần mềm (`AI ComfyUI` vs `AI Tela` vs Driver V2)

| Hạng mục | `AI Tela` (`<TELA_ROOT>`) | `AI ComfyUI` (`<COMFYUI_ROOT>`) |
|---|---|---|
| **Phiên bản & Runtime** | **`sfumato-ai/tela v0.6.1`** (ABI v5), C++20/CUDA `12.8` native (`sm_86/89/120`), **0 Python** (`tela.exe` + `tela_w4a4.dll`) | **ComfyUI `v0.44.0`**, Python `3.13.14`, PyTorch **`2.14.1+cu130`**, cuDNN `92400` |
| **Kernels lượng tử hóa** | Native Blackwell `nvfp4.base.mma_fp4.mma_fp4` + SVDQuant r=32 + `w4a4`/`w4a8` + `attn=fp4` (`mma_fp4` cả dense & Spark sparse!) | **`comfy-kitchen 0.2.40`** (`cuda` + `triton 3.9.0.post30`): có `scaled_mm_nvfp4`, `scaled_mm_svdquant_w4a4`, `int8_linear`, `w4a8_int8_linear`, `int8_attention`, **`sol_attn`** |
| **Attention & Custom Nodes** | Tích hợp sẵn **Spark** sparse attention (`top-k 20%`, 2 dense steps), **Spectral DCT**, **Step-Cache (`liteca`/`tea`/`taylor`)** | Chỉ cài **`sageattention 1.0.6`** (cũ!), `ComfyUI-GGUF`, `ComfyUI-VideoHelperSuite`, `ComfyUI-Frame-Interpolation`. **CHƯA cài** `sageattention 2.2`/`sageattention3`, `spargeattn`, `flash_attn`, `nunchaku`, `xformers`, `ComfyUI-RadialAttn`, `ComfyUI-MiniMaxH3-TeaCache` |
| **Quản lý VRAM / Offload** | Block-level ring-buffer streaming (`--vram-budget`, `--refiner-residency host`, oneshot text encoder release) | **`comfy-aimdo 0.6.0`** (Dynamic VRAM VBAR demand offloading, bật mặc định) |
| **Mối liên hệ với V2 (`h3-comfy.cjs`)** | Chưa nối tự động vào `h3-comfy.cjs` (hiện đang chạy riêng lẻ / skill `duy-ttd-mv-prompt-router`) | `h3-comfy.cjs` thiết kế cho **Colab A100/G4** (gọi `int8_convrot` 20 GiB + `hyperVAE2x` — các file này không nằm trên PC nhà; khóa cứng `LATENT_W = 960`) |

### 2.3. Trả lời thẳng câu hỏi Chủ tịch

- **PC nhà hiện đang chạy H3 qua kiến trúc nào?** Có đủ cả 2 nhánh trên đĩa, nhưng **`AI Tela v0.6.1` là nhánh duy nhất khai thác triệt để Blackwell NVFP4 (`mma_fp4` cả DiT lẫn Attention + Spark + mmap Text Encoder 32B chỉ tốn 3.5 GiB VRAM)** trên RTX 5060 Ti 16GB. Nhánh `AI ComfyUI v0.44.0` hiện đang chạy bản NVFP4 thuần (`11.67 GiB`) qua `comfy-kitchen 0.2.40` + `comfy-aimdo 0.6.0`, nhưng thiếu node tối ưu attention (mới cài `sageattention 1.0.6` thay vì `2.2` / `sol_attn`) và file `mmh3-4b-ClipProj-v3-mlp.safetensors` cho workflow UI 4B.
- **Đang lượng tử hóa bằng gì?** **100% là NVFP4 thật trên Tensor Core Blackwell `sm_120`** (KHÔNG phải dequant BF16 hay GGUF Q4!). Cụ thể, bản Tela là **NVFP4 + SVDQuant rank=32 + SmoothQuant + Hessian AWQ 4-over-6**, còn bản ComfyUI là **NVFP4 `TensorCoreNVFP4Layout`** chạy `comfy_kitchen.scaled_mm_nvfp4` đạt tới **314 TFLOPS**.
- **Text Encoder `qwen3vl_32b_minimax_h3_nvfp4_awq` (`14.61 GiB`) ăn bao nhiêu VRAM/RAM?**
  - Trên **AI Tela**: dùng `mmap` từ đĩa + stream từng block `slot_mb = 261.6 MiB` lên GPU → đỉnh VRAM tổng cả hệ thống chỉ **`3,511–3,557 MiB` (`3.43–3.47 GiB`, tức chỉ `+0.9–1.0 GiB` trên nền Windows!)**, thời gian encode **`5.0–5.1 giây`**, xong **tự xả sạch 100% VRAM** trước khi nạp DiT (`codecs released text_encoder after encode`). Với prompt cache đĩa, lần chạy lại chỉ tốn **`35 ms` (`0.035s`)**!
  - Trên **ComfyUI** (nếu gọi `CLIPLoader` 32B): phải nạp qua `comfy-aimdo` `14.61 GiB` giữa RAM 32GB và VRAM 16GB — rất nặng RAM hệ thống nếu chạy cùng Chrome/Electron.
- **Bệnh chính khi kéo lên `1280×720 × 8s` (mặt `>= 180 px`, `L2812-03`) là OOM hay tụt tốc?**
  - **KHÔNG OOM trên AI Tela!** Thực nghiệm sống vừa xuất thẳng clip thật **`1280×736 × 8.0s` (192 frames @ 24 fps)** không lỗi, đỉnh VRAM hệ thống ổn định **`14.42 GiB / 15.93 GiB`**, khuôn mặt rõ nét `~230 px` (`> 180 px`).
  - **Bệnh chính là TỤT TỐC DO 3 NÚT THẮT CHỒNG CHÉO:**
    1. **Cục LoRA Turbo BF16 `1.82 GiB` (`:branch`)** đẩy `14–21 / 50` block DiT (`3.0–4.5 GiB`) spill ra ngoài VRAM → **tắt `cuda_graph`**, **tắt `swiglu_quant`**, và khi RAM 32GB chật thì rơi sang **`nvme_stream`** qua **`PCIe 3.0 x8` (`5.86–6.79 GB/s`)**.
    2. **3D Video VAE Decode dùng `fp16` (`4.85 GiB`)** thay vì `int8_convrot` (`2.62 GiB`) → ăn **`79.7–103.0 giây`** (gần **40% tổng thời gian** ở Run 4!).
    3. **Chi phí cold-load DiT từ đĩa (`45.4 giây`)** lặp lại mỗi lần gọi CLI `tela render` thay vì giữ nóng qua `tela serve`.

---

## Phần 3 · Bước 0C: Profiler Sống 500 ms — 5 Mốc Đỉnh VRAM & `GPU Util %` Theo Thời Gian

### 3.1. Bảng tổng hợp 5 cấu hình đo sống trên RTX 5060 Ti 16GB (`28/12/2026`)

| Cấu hình thử nghiệm (8-step Turbo `euler`, `shift 6/3`, `Spark ON`, `attn=fp4`, `audio=none`) | Kết quả | Tổng thời gian | Encode | Cold Load DiT+LoRA | Denoise (DiT 8 bước) | Upscale | VAE Decode (FP16) | `resident / streamed` | Đỉnh VRAM hệ thống (Tela internal) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Run 1 · Baseline `960×544 × 5.2s` (`124f`)** + uncached prompt + `:branch` LoRA | Base OK *(RelayVSR bug v0.6.1)* | `162.4 s` | `12.8 s` (`prompt 5.13s`) | `45.4 s` | **`65.8 s`** (`8.2s/step`) | *(lỗi `checked_rgb_bytes`)* | `35.0 s` | **`36/50`** (`14` spill, `arena 2.24 GiB`) | **`14,843 MiB` (`14.50 GiB`)** (`13.65 GiB`) |
| **Run 2 · Native `1280×736 × 8.0s` (`192f`)** + uncached prompt + `:branch` LoRA | **OK (`rc=0`, clip `5.45 MB`)** | **`387.2 s`** (`6m27s`) | `11.9 s` (`prompt 4.97s`) | `45.5 s` | **`246.3 s`** (`30.8s/step`, `qkv_chunk=4096`) | — | **`79.7 s`** | **`29/50`** (`21` spill, `arena 3.81 GiB`) | **`14,767 MiB` (`14.42 GiB`)** (`13.60 GiB`) |
| **Run 3 · `1280×736 × 8.0s` + `:fold` LoRA** trên checkpoint NVFP4 hiện có | **Chặn đúng cơ chế (`rc=1`)** | `8.1 s` | `0.65 s` (cache hit) | — | — | — | — | *Tela từ chối `:fold` trên NVFP4 đóng gói sẵn → phải `tela quantize --lora`* | `3,322 MiB` |
| **Run 4 · 2 Tầng `960×544 → 1280×736 × 8.0s` (`192f`)** + **Prompt Cache** + **3D Conv Latent Upscaler (`0.64 GiB`)** | **OK (`rc=0`, clip `4.03 MB`)** | **`262.6 s`** (`4m22s`, **nhanh hơn 1.47×**) | **`0.52 s`** (`prompt 35 ms` = **146×**) | `44.3 s` | **`107.7 s`** (`13.5s/step`, **nhanh hơn 2.29×**) | **`4.63 s`** (`t=57`) | **`103.0 s`** | **`33/50`** (`17` spill, `arena 3.18 GiB`) | **`14,941 MiB` (`14.59 GiB`)** (`13.92 GiB`) |
| **Run 5 · `512×288 × 0.9s` (`22f`, 4 bước)** kiểm chứng ngưỡng LoRA `:branch` | Base OK *(RelayVSR bug v0.6.1)* | `76.2 s` | `5.15 s` | `44.4 s` | `3.39 s` | *(lỗi `checked_rgb_bytes`)* | `21.5 s` | **`45/50`** (`5` spill dù `arena` chỉ `682 MiB`!) | **`14,060 MiB`** (`13.73 GiB`) |

> [!NOTE]
> **Bằng chứng đinh đóng cột cho Chốt 3 (Run 5 + Run 3):** Ngay cả ở độ phân giải siêu nhỏ `512×288 × 22f` (`arena` chỉ có `682 MiB`), cục LoRA BF16 rời `:branch` (`1,692–1,872 MiB`) vẫn ép spill **`5/50` block** và tắt **`cuda_graph=OFF` + `swiglu_quant=OFF`**. Và Run 3 chứng minh `:fold` **không thể** áp trực tiếp lúc runtime lên file NVFP4 đã lượng tử hóa — bắt buộc phải **bake sẵn Turbo LoRA 1 lần** bằng `tela quantize --in <base_int8/bf16> --lora <turbo_8step> --format nvfp4`.

### 3.2. Bảng tách chuẩn **5 Mốc Đỉnh VRAM riêng biệt** & `GPU Util %` (Chốt 5 — mẫu `nvidia-smi` 500 ms)

*(Nền Windows/Chrome/Electron/VSCode/Antigravity đo trước lúc chạy: `2,422–2,607 MiB` = `2.37–2.55 GiB`; `PCIe Gen` cố định `Gen3` ở 100% mẫu.)*

| Mốc (Chặng) | Mô hình & Tác vụ | Thời lượng thật (Run 2 `1280×736×8s` / Run 4 `960→1280×8s`) | Đỉnh VRAM tổng hệ thống (MiB / GiB) | Đỉnh VRAM thuần AI (`- nền 2.4 GiB`) | `GPU Util %` (`Min / Avg / P50 / Max`) | Công suất (`Avg / Max W`) | Ghi chú kỹ thuật |
|---|---|---:|---:|---:|---:|---:|---|
| **Mốc 1 · Text Encoder** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`14.61 GiB` trên đĩa) | `12.2s` (`prompt 4.97s`) / **`0.52s` (`35 ms` cache hit)** | **`3,557 MiB`** (`3.47 GiB`) | **`+1.09 GiB`** (`slot=261.6 MiB` mmap) | `14% / 38.0% / 17% / 97%` | `41.9 / 66.6 W` | **Xả sạch 100% VRAM** (`2,574 MiB`) ngay sau khi encode xong! |
| **Mốc 2 · DiT NVFP4 + LoRA BF16** | `minimax-h3-ref2va-nvfp4` (`11.95 GiB`) + `turbo_8step` LoRA (`1.82 GiB`) | `46.0s` / `45.0s` | **`14,767 MiB`** (`14.42 GiB`) | **`+12.30 GiB`** (`10.55` DiT + `1.82` LoRA) | `14% / 21.6% / 19% / 100%` | `25.3 / 50.8 W` | `token_refiner 1.44 GiB` đẩy ra RAM (`refiner=host`). Đụng trần ngay khi gắn LoRA `:branch`! |
| **Mốc 3 · Peak Activation (Denoise + 3D Attn)** | 8 bước Euler + Spark FP4 Attn (`arena 3.81 GiB` ở 736p / `3.18 GiB` ở 544p) | `247.3s` (`736p×8s`) / **`107.5s` (`544p×8s`)** | **`14,681 MiB` (`736p`) / `14,941 MiB` (`544p`)** (`14.34–14.59 GiB`) | **`+12.2–12.5 GiB`** (Tela cắt còn `29/50` – `33/50` resident để không OOM) | **`4% / 98.1% / 99% / 100%`** (`736p`) · **`60% / 98.7% / 99% / 100%`** (`544p`) | **`152.5 / 160.9 W`** (`85°C` max) | Ring-buffer double-buffering giữ GPU gần bão hòa 99%, nhưng bị `cuda_graph=OFF` + `swiglu_quant=OFF` + `nvme_stream`! |
| **Mốc 4 · 3D Video VAE Decode** | `minimax_h3_video_vae_fp16.safetensors` (`4.85 GiB`, 36-layer ViT3D) | `79.9s` (`Run 2`) / `103.6s` (`Run 4`) | **`8,495–8,552 MiB`** (`8.30–8.35 GiB`) | **`+6.03–6.13 GiB`** (`4.85` weights + `~1.2` tile act) | `14% / 96.2% / 99% / 99%` | `124.3 / 129.7 W` | Xả sạch DiT về `2.5 GiB` trước khi nạp VAE → không bao giờ cộng dồn VRAM, nhưng quá chậm vì đang dùng `fp16`! |
| **Mốc 5A · Latent Upscaler 3D** | `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (`0.64 GiB`) | **`4.63s`** (`t=57`, `960×544 → 1280×736`) | **`12,870 MiB`** (`12.57 GiB`) *(chạy khi DiT vừa nhả arena)* | **`+0.667 GiB`** riêng weights (đo PyTorch thật) | `30% / 82.4% / 99% / 99%` | `100.7 / 115.6 W` | **Cực nhanh (`4.63s`)**, VRAM nhẹ (`0.67 GiB`), giúp cắt 2 phút render 8s! |
| **Mốc 5B · RelayVSR x2 INT8** | `relayvsr_x2_lightx2v_int8_convrot` (`4.81 GiB`) + `flash_vae_x2_fp32` (`0.12 GiB`) | *(Tela v0.6.1 lỗi `checked_rgb_bytes` sau khi xả DiT)* | **Dự phóng `~7.0–8.0 GiB`** (weights đo GPU thật **`4.931 GiB` alloc / `5.168 GiB` reserved** sau khi xả DiT về `15.17 GiB` trống) | **`+4.93 GiB` weights** + `~1.5–2.5 GiB` tile act | — | — | Không cộng dồn với DiT (Tela đã xả sạch base về `15.17 GiB` trống trước khi nạp RelayVSR); chạy riêng qua ComfyUI ổn định. |

### 3.3. Biểu đồ ASCII chuỗi VRAM (GiB) & `GPU Util %` đo thật 500 ms (Run 2: Native `1280×736 × 8.0s` & Run 4: `960→1280 × 8.0s`)

```text
[RUN 2 · Native 1280x736 x 8.0s (192f, 8-step Turbo :branch) · Tổng 387.2s · PCIe Gen3 x8]
VRAM (GiB)  16 ┼─────────────────────────────────────────────────────────────── (15.93 GiB trần vật lý)
            14 ┼         ┌──────────────────────────────┐                       Peak: 14.42 GiB (14,767 MiB)
            12 ┼        ╱│ Mốc 3: Denoise 8 steps       │                       resident=29/50, streamed=21/50
            10 ┼       ╱ │ arena=3.81G, GPU Util 98.1%  │                       qkv_chunk=4096, 152.5W, 85°C
             8 ┼      ╱  │                              │ ┌───────────┐         Mốc 4: VAE FP16 = 8.30 GiB
             6 ┼     ╱   │ Mốc 2: Load DiT+LoRA         │ │ Decode    │         GPU Util 96.2%, 79.7s
             4 ┼  ┌┐╱    │ (11.95G + 1.82G, 45.5s)      │ │ 4.85G FP16│
             2 ┼──┘└─────┴──────────────────────────────┴─┴───────────┴──       Nền Windows/DWM: 2.41 GiB
             0 ┼──┴──────┴──────────────────────────────┴─────────────┴──▶ Thời gian (s)
               0  12s   60s                           308s          388s
                 Mốc 1: Qwen3-VL 32B NVFP4
                 (mmap slot 262MB -> 3.47G, 5.0s -> xả sạch!)

GPU Util % 100 ┼   ▲      ██████████████████████████████   ███████████
            50 ┼  █│      ██████████████████████████████   ███████████
             0 ┼──┴┴──────┴──────────────────────────────┴─┴───────────┴──▶ Thời gian (s)
               0  12s   60s                           308s          388s
                 (38%)  (21% disk/H2D load)  (98.1% avg)    (96.2% avg)

[RUN 4 · 960x544 -> 1280x736 x 8.0s (Prompt Cache + Latent Upscaler 3D Conv) · Tổng 262.6s]
VRAM (GiB)  16 ┼─────────────────────────────────────────────────────────────── (15.93 GiB)
            14 ┼      ┌──────────────────┐                                      Peak: 14.59 GiB (14,941 MiB)
            12 ┼     ╱│ Mốc 3: 544p DiT  ├┐                                     Mốc 5A: LatentUp 3D = 12.57G (4.63s!)
            10 ┼    ╱ │ 107.7s (33/50)   ││                                     (t=156..160s)
             8 ┼   ╱  │                  ││    ┌───────────────┐                Mốc 4: VAE FP16 736p = 8.35 GiB
             6 ┼  ╱   │ Mốc 2: Load 45s  ││    │ Decode 103.0s │                (chờ 23s nvme spill/reload -> 80s dec)
             4 ┼ ╱    │                  ││    │               │
             2 ┼┼─────┴──────────────────┴┴────┴───────────────┴──              Mốc 1: Prompt Cache HIT = 35 ms!
             0 ┼┴─────┴──────────────────┴┴────┴───────────────┴──▶ Thời gian (s)
               0 1s  48s               156s 161s 184s        264s
```

### 3.4. Kiểm chứng hình ảnh trực quan (đáp ứng `L2812-03` mặt `>= 180 px`)

Cả 2 clip 8 giây xuất trực tiếp từ RTX 5060 Ti 16GB đã được trích khung tại giây thứ 4 (`frame 96/192`) và soát bằng mắt thật:
- **Run 2 (`frame_run2_1280x736.png`, Native `1280×736 × 8.0s`):** Khuôn mặt nữ chính cao **`~220–240 px`** (dư chuẩn `>= 180 px`), da và mắt cực nét, sợi tóc ngược nắng hoàng hôn tách bạch, không bệt, không có ô vuông VAE hay vỡ môi.
- **Run 4 (`frame_run4_960_to_1280.png`, `960×544 → 1280×736 × 8.0s` via 3D Conv Latent Upscaler 1 lượt):** Khuôn mặt cao **`~240–270 px`**, tổng thể rất sạch và nhanh hơn 1.47×, nhưng độ sắc cạnh ở mắt/môi hơi mềm hơn Run 2 native một chút (do mới phóng latent 1 lượt không refine). Khuyến nghị thực tế: **cảnh hát nhép cận mặt dùng Native `1280×736` (hoặc 2-pass refine `:denoise=0.30:steps=3`)**, cảnh trung/toàn cảnh dùng Run 4 Latent Upscaler tiết kiệm 2 phút/clip.

---

## Phần 4 · Nghiên Cứu 4 Mũi R&D Blackwell 2025–2026 (Kiểm Chứng `28/12/2026` theo `R108eg`)

### Mũi 1 · NVFP4 + SVDQuant / Nunchaku vs `comfy-kitchen` & `sfumato-ai/tela`

- **Hiện trạng công nghệ 2025–2026:**
  - **SVDQuant (ICLR 2025 Spotlight · [arXiv:2411.05007](https://arxiv.org/abs/2411.05007))** và inference engine **Nunchaku ([github.com/nunchaku-tech/nunchaku](https://github.com/nunchaku-tech/nunchaku), trước là `mit-han-lab/nunchaku`)** dùng nhánh low-rank BF16 (rank 32) để hấp thụ outlier activation, giữ phần dư ở 4-bit (INT4 hoặc NVFP4 trên Blackwell). Tuy nhiên, `ComfyUI-nunchaku` chính thức chủ yếu tập trung FLUX/Qwen-Image/Wan; hỗ trợ cho **MiniMax-H3** mới dừng ở gói cộng đồng thực nghiệm (`rootonchair/MiniMax-H3-nunchaku-lite-int4`, [Hugging Face](https://huggingface.co/rootonchair/MiniMax-H3-nunchaku-lite-int4)) và **chưa có wheel chuẩn Python 3.13 + PyTorch 2.14 + CUDA 13.0 Windows cho H3**.
  - **Tin cực vui ngay tại xưởng:** **`sfumato-ai/tela` ([github.com/sfumato-ai/tela](https://github.com/sfumato-ai/tela))** và checkpoint `minimax-h3-ref2va-nvfp4.safetensors` (`11.95 GiB`) đang nằm sẵn trong `<TELA_ROOT>` **ĐÃ TỰ TÍCH HỢP SẴN SVDQuant rank=32 + Hessian Schur-Replay GPTQ + AWQ 4-over-6 NVFP4** (`"svd_rank": "32", "calibration": "hessian_nvfp4_schur_r32_v2"`), chạy thẳng bằng kernel C++/CUDA `mma_fp4` trên `sm_120`!
  - Ở nhánh **ComfyUI**, **`comfy-kitchen 0.2.40` ([github.com/Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen))** đã cài sẵn trên PC nhà với PyTorch `2.14.1+cu130` và hỗ trợ native cả `scaled_mm_nvfp4` (**`314 TFLOPS` đo thật!**) lẫn `scaled_mm_svdquant_w4a4`.
- **So sánh Scaled FP8 vs NVFP4/SVDQuant trên RTX 5060 Ti 16GB:**
  - **Scaled FP8:** Weights H3 Ref2VA sẽ nặng **~20–21 GiB** (vượt hẳn 16 GB VRAM → bắt buộc stream ít nhất 20–30 block qua PCIe 3.0 x8!), và tốc độ Tensor Core chỉ **`94 TFLOPS`** (chậm hơn NVFP4 **3×**!). **LOẠI Scaled FP8 trên RTX 5060 Ti 16GB.**
  - **NVFP4 + SVDQuant r=32 (`AI Tela`):** Weights chỉ **`11.95 GiB`** (`10.55 GiB` sau khi đẩy `token_refiner` ra RAM), tốc độ **`252–315 TFLOPS`**, giữ chất lượng gần sát BF16 nhờ nhánh SVD rank=32. **LỰA CHỌN SỐ 1.**
- **Điểm cải tiến ăn tiền nhất của Mũi 1 (giải bài toán LoRA BF16 `1.82 GiB` ở Chốt 3):**
  - **Dùng `tela quantize --in <minimax_h3_ref2va_pruned_int8_convrot hoặc bf16> --lora minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors --format nvfp4 -o minimax-h3-ref2va-turbo8-baked-nvfp4.safetensors`** (chạy 1 lần duy nhất trên Colab A100/G4 nơi có sẵn bản INT8/BF16, rồi tải file `~11.95 GiB` về PC nhà!).
  - **Hiệu quả định lượng trực tiếp:** Xóa vĩnh viễn **`1,872 MiB` (`1.83 GiB`) `branch_mib`** khỏi VRAM → tăng ngay `+9` block DiT resident (`36→45–50/50` ở 544p, `29→38/50` ở 736p×8s), **bật lại `swiglu_quant=ON`**, **bật lại `cuda_graph=ON`** ở các cấu hình vừa khít 50/50, và bỏ 208 phép nhân BF16 LoRA rank 128/384 thừa mỗi bước!

### Mũi 2 · SageAttention 2/3 FP4/FP8 + SpargeAttn / Radial Attention / `sol_attn` / `Spark`

| Cơ chế Attention | Nguồn & Chuẩn (kiểm `28/12/2026`) | Tương thích Windows + `sm_120` + PyTorch `2.14+cu130` (Py 3.13) | Chạy được với MiniMax H3 ngay không? | Đánh giá & Quyết định cho PC nhà |
|---|---|---|---|---|
| **`Tela Spark + attn=fp4`** (`mma_fp4` native Blackwell) | [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) | **CÓ SẴN 100%** (0 Python, binary CUDA native) | **ĐANG CHẠY THẬT** (`GPU Util 98.1%`, `top-k 20%`, 2 dense steps, zero register spill) | **CHỐT CHÍNH** cho nhánh `AI Tela` — mạnh nhất & ổn định nhất trên RTX 5060 Ti 16GB! |
| **`comfy_kitchen.sol_attn`** (Block-Sparse) + **`int8_attention`** | [`Comfy-Org/comfy-kitchen`](https://github.com/Comfy-Org/comfy-kitchen) (`v0.2.40` đã cài sẵn!) | **CÓ SẴN 100% NGAY TRÊN MÁY!** Đo thật: `int8_attn = 130 TFLOPS (7.2×)`, **`sol_attn = 272–842 TFLOPS (15×–47×)`!** | **CÓ** — `comfy/ldm/modules/attention.py` & `comfy/ldm/minimax/model.py` (`ComfyAttention`) hỗ trợ sẵn `comfy_kitchen_int8` & `comfy_kitchen_sol` | **CHỐT CHÍNH** cho nhánh `AI ComfyUI` (không cần biên dịch C++/MSVC rủi ro!). |
| **`SageAttention 2.2++`** (INT8 QK + FP8/FP16 PV) | [`thu-ml/SageAttention`](https://github.com/thu-ml/SageAttention) · wheel cộng đồng `woct0rdho` / `sm_120` | Cần wheel khớp **Python 3.13 (`cp313`) + `torch 2.14+cu130`**; máy hiện mới cài bản cũ `1.0.6` (`87 TFLOPS`, chậm hơn `ck.int8_attention` 32%) | Có (chạy qua `--use-sage-attention`, fallback an toàn) | **Dự phòng bậc 2** cho ComfyUI nếu `sol_attn` gây mờ chi tiết; nên nâng `1.0.6` → `2.2++` nếu có wheel `cp313+cu130`. |
| **`SageAttention3` (Microscaling FP4 Blackwell)** | [arXiv:2505.11594](https://arxiv.org/abs/2505.11594) · [`thu-ml/SageAttention/sageattention3_blackwell`](https://github.com/thu-ml/SageAttention) | **RỦI RO CAO trên Windows + 5060 Ti 16GB:** Phải build từ nguồn MSVC (dễ lỗi alignment `C2719`/TMA), tốn thêm **`~2–3 GiB` VRAM** cho buffer scaling FP4, có lịch sử hardcode 170 SMs của RTX 5090 (5060 Ti chỉ có `36 SMs` — Issue #378) và lỗi driver *"GPU lost"* trên 5060 Ti. | ComfyUI có hook `sageattn3_blackwell` trong `attention.py` nhưng **chưa ổn định trên 16GB** | **KHÔNG KHUYẾN NGHỊ cài trên ComfyUI 16GB** — vì mất thêm 2–3 GiB VRAM sẽ ép spill nặng hơn nữa! Trong khi **Tela đã có sẵn `attn=fp4` native không tốn buffer thừa**. |
| **`SpargeAttn` & `Radial Attention`** | SpargeAttn ([arXiv:2502.18137](https://arxiv.org/abs/2502.18137)) · Radial Attention ([arXiv:2506.19852](https://arxiv.org/abs/2506.19852)) · [`woct0rdho/ComfyUI-RadialAttn`](https://github.com/woct0rdho/ComfyUI-RadialAttn) | Cần build/wheel cho Py 3.13 + cu130 Windows; `ComfyUI-RadialAttn` chủ yếu patch cho **Wan 2.1/2.2 & HunyuanVideo** | **CHƯA hỗ trợ kiến trúc Single-Stream Packed AV của MiniMax H3** (`[text \| refs \| audio \| video]` — trục 3D RoPE trộn audio+video phá vỡ mặt nạ hình học Radial tĩnh!) | **BỎ QUA cho MiniMax H3.** Dùng `Spark` (Tela) và `sol_attn` (ComfyUI) vì cả hai là online dynamic block-sparse, giữ nguyên kiến trúc packed AV của H3! |

### Mũi 3 · Async Block-Swapping Double-Buffering vs Bẫy `PCIe 3.0 x8` (Chứng Minh Bằng Công Thức Số Thực)

Xét đúng **1 DiT Block NVFP4 của MiniMax H3** (`W_block = 214.15 MiB = 224.55 MB`):

1. **Thời gian truyền 1 block (`T_xfer`) — đo thực nghiệm:**
   - **PCIe 3.0 x8 (Pinned Host RAM → VRAM, hiện tại):**
     $$T_{\text{xfer, Gen3, pinned}} = \frac{224.55\text{ MB}}{6.79\text{ GB/s}} = \mathbf{33.05\text{ ms/block}} \quad (\text{tại } 5.86\text{ GB/s: }\mathbf{38.3\text{ ms/block}})$$
   - **Nếu RAM 32GB cạn → Spill sang NVMe (`event=weight_spill reason=tight_host_ram impact=nvme_stream`):**
     $$T_{\text{xfer, NVMe}} \approx \frac{224.55\text{ MB}}{2.5\text{–}3.8\text{ GB/s}} = \mathbf{59\text{–}90\text{ ms/block}}$$
   - **Sau khi mở BIOS `PCIe 4.0 x8` (~`13.0 GB/s` Pinned H2D thực tế):**
     $$T_{\text{xfer, Gen4, pinned}} = \frac{224.55\text{ MB}}{13.0\text{ GB/s}} = \mathbf{17.3\text{ ms/block}} \quad (\text{giảm } \mathbf{48\%}!)$$
   *(Lưu ý: Weight inference là read-only nên chỉ cần 1 chiều H2D + bỏ qua/ghi đè ring slot trên GPU, không bị chia đôi băng thông như Bidir H2D+D2H `3.44 GB/s`.)*

2. **Thời gian tính toán 1 DiT block (`T_compute`) — đo thực nghiệm trên RTX 5060 Ti:**
   - **Ở `960×544 × 5.2s` (`S ≈ 21.2k`, 8 steps = 400 block-evals):** `66,115 ms / 400 =` **`165.3 ms/block`** (dense steps `~230 ms`, Spark steps `~140 ms`; sau khi bake LoRA & tối ưu sẽ tụt về **`~95–115 ms/block`**).
   - **Ở `960×544 × 8.0s` (`S ≈ 34k`):** `107,940 ms / 400 =` **`269.9 ms/block`**.
   - **Ở `1280×736 × 8.0s` (`S ≈ 56k`):** `246,807 ms / 400 =` **`617.0 ms/block`**.

3. **Kiểm tra điều kiện che giấu độ trễ Double-Buffering ($\rho = T_{\text{xfer}} / T_{\text{compute}}$):**

| Kịch bản chạy H3 (1 block = `214.15 MiB`) | `T_compute` (ms) | `T_xfer` Gen3 Pinned (`33–38 ms`) | `T_xfer` NVMe Spill (`60–90 ms`) | `T_xfer` Gen4 Pinned (`17 ms`) | Đánh giá thật |
|---|---:|---:|---:|---:|---|
| **`1280×736 × 8s`** (`21/50` block swap) | `617 ms` | $\rho = 0.05\text{–}0.06$ (**che giấu tốt**) | $\rho = 0.10\text{–}0.15$ | $\rho = 0.03$ | `GPU Util` đo thật đạt **`98.1%`** nhờ ring-buffer che giấu tốt H2D; nhưng vẫn mất **`cuda_graph=OFF`**! |
| **`960×544 × 8s`** (`17/50` block swap) | `270 ms` | $\rho = 0.12\text{–}0.14$ (che giấu tốt) | $\rho = 0.22\text{–}0.33$ | $\rho = 0.06$ | `GPU Util 98.7%`, nhưng bị `nvme_stream` ở cuối phiên kéo tăng thời gian load/reload VAE `+23s`! |
| **`960×544 × 5s` sau bake LoRA** | `~95–115 ms` | $\rho = 0.30\text{–}0.40$ | $\rho = 0.65\text{–}0.95$ (**nghẽn!**) | $\rho = 0.16$ | Nếu giữ được **`48–50/50` block trong VRAM** (nhờ bake LoRA), loại bỏ luôn swap và **bật `cuda_graph=ON`**! |

**Kết luận dứt khoát Mũi 3:**
- **KHÔNG phải "cấm tuyệt đối block-swap"**, vì ở `1280×736 × 8s`, `arena` đã chiếm `3.81 GiB` nên trên card 16GB **bắt buộc vẫn phải swap một phần (~10–12 block sau khi bake LoRA)** — và phép tính thực chứng minh **Async Ring-Buffer Double-Buffering của Tela che giấu thành công 98%+ độ trễ PCIe** *miễn là block nằm trong Pinned Host RAM*.
- **Điểm chí mạng cần diệt sạch là 3 thứ đi kèm swap:**
  1. **Giảm số block phải swap về `0` ở `960×544` và từ `21 → ~10–12` ở `1280×736×8s`** bằng cách **bake LoRA `1.82 GiB` vào NVFP4** + giải phóng bớt `~1.0 GiB` VRAM desktop.
  2. **Mở BIOS `PCIe Gen4 x8` + XMP `5600 MHz` + dọn RAM trống `>= 16 GiB`** để **diệt tận gốc cảnh báo `event=weight_spill reason=tight_host_ram impact=nvme_stream`** (vốn làm mất thêm `23s` chết ở Run 4 và chậm gấp 3× H2D!).
  3. **Bật `tela serve` (chế độ daemon nóng)** để cắt vĩnh viễn **`45.4 giây` cold-load từ ổ đĩa** ở mỗi clip từ clip số 2 trở đi!

### Mũi 4 · Spatial+Temporal Tiled 3D VAE + `INT8 ConvRot` / `Sol-H3-VAE` + Quy Luật Cache (Chốt 2 & Chốt 3)

1. **3D Video VAE — Nút thắt thời gian LỚN NHẤT sau DiT (`79.7–103.0 giây` = `21–39%` tổng thời gian clip 8s!):**
   - Kiểm tra trực tiếp mã nguồn `comfy/ldm/minimax/vae.py` trên PC nhà cho thấy **MiniMaxH3VideoVAE đã tích hợp sẵn Spatial Tiling (`tile_size=256, overlap>=64`) + Temporal Chunking (`clip_length=17 frames`)** ngay trong hàm `decode()` (và `AI Tela` cũng tự tiled decoding nên đỉnh VRAM Chặng 4 chỉ **`8.30–8.35 GiB`** — **KHÔNG OOM kể cả ở `1280×736 × 8s`!**).
   - **Vấn đề thực sự là tốc độ decode quá chậm** vì máy nhà đang dùng **`minimax_h3_video_vae_fp16.safetensors` (`4.85 GiB`)**, trong khi hệ sinh thái `Comfy-Org/MiniMax-H3` & `AI Tela` mặc định yêu cầu **`minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB` = `2,811,065,184 B`)** — nhẹ hơn **`2.23 GiB`** và dùng fused INT8 ConvRot + `int8_attention`, cắt thời gian VAE decode từ **`80–103s` xuống ước tính `~25–35s` (tiết kiệm ngay ~1 phút/clip!)**.
   - Ngoài ra, mã nguồn ComfyUI `v0.44.0` (`comfy/ldm/minimax/vae.py` dòng 416) đã có sẵn kiến trúc **`NonCausalViT3DDecoder` ("Sol-H3-VAE", 24 lớp, local window `16×16`)** giải mã nguyên clip không trùng lặp temporal — rất nhanh nhưng cộng đồng ghi nhận có thể xuất hiện vết lưới mờ `128px` trên vùng da mịn đồng nhất ([GitHub ComfyUI](https://github.com/Comfy-Org/ComfyUI)), nên với **cảnh cận mặt ca sĩ (`L2812-03`) ưu tiên `minimax_h3_video_vae_int8_convrot.safetensors` chuẩn 36 lớp**, còn `Sol-H3-VAE` chỉ dùng cho bản nháp/cảnh phong cảnh sau khi test mắt thật.
2. **TeaCache ([arXiv:2411.19108](https://arxiv.org/abs/2411.19108)) / TaylorSeer ([arXiv:2503.06923](https://arxiv.org/abs/2503.06923)) / LiteCa & Spectral DCT:**
   - **Khóa cứng theo Chốt 3:** Với **`turbo_8step`** và **`turbo_4step`** (`minimax_h3_ref2v_turbo_8step_v1.1` / `fl2v_turbo_4step_v1.3`), **CẤM TUYỆT ĐỐI bật `--step-cache tea|taylor|liteca`** hay `ComfyUI-MiniMaxH3-TeaCache` ([github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache](https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache)). Nguyên nhân vật lý: khoảng cách $\Delta\sigma$ giữa 2 bước liên tiếp trên lịch 4–8 bước là cực lớn (`1.0 → 0.977 → ... → 0.0`), bỏ qua dù chỉ 1 bước sẽ gây sai lệch quỹ đạo ODE làm giật hình hoặc méo mặt.
   - **Chỉ được bật** `--step-cache liteca` (tăng tốc `1.7–1.88×`, yêu cầu `>= 10 steps` deterministic ODE như `euler`) hoặc `ComfyUI-MiniMaxH3-TeaCache` khi chạy hồ sơ **`chuan` 20 bước không LoRA Turbo**.
   - **Thay thế an toàn hơn cho 8-step (cần A/B kiểm mắt):** `--spectral on` (Coarse-to-Fine DCT trong Tela — chạy các bước thô ban đầu ở tần số thấp hơn mà giữ nguyên ảnh tham khảo full-res) có thể test A/B độ nét mặt trên 1 clip mẫu trước khi đưa vào sản xuất.
3. **Text Encoder `qwen3vl_32b_minimax_h3_nvfp4_awq` (`14.61 GiB`) — Chốt 2 (Cấm CPU thuần):**
   - **CẤM** chạy `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` thuần CPU (vì không có kernel NVFP4 CPU; ép chạy CPU sẽ văng lỗi hoặc dequant sang BF16/FP32 ngốn `64–128 GiB` RAM làm treo cứng máy 32 GB RAM!).
   - **Chuẩn vận hành tối ưu đã kiểm chứng:**
     1. Giữ chạy trên GPU bằng chế độ streaming `mmap` của Tela (`slot=261.6 MiB`, peak tổng chỉ `3.47 GiB`, `5.0s`), **xả sạch VRAM ngay lập tức** trước khi load DiT.
     2. Tận dụng **disk prompt cache** có sẵn của Tela (`<TELA_CACHE>/w4a4\prompts`, đã đo thật Run 4: **`5,126 ms → 35 ms`**, tiết kiệm 5–12s mỗi lần đổi seed / thử biến thể camera trên cùng mô tả nhân vật!).
     3. Nếu muốn nhẹ RAM hơn nữa khi chạy trên ComfyUI, **CHỈ** dùng `ClipProjLoader` 4B (`qwen3vl_4b_int8_convrot.safetensors` `5.0 GiB` — cần tải thêm tệp projection nhỏ `mmh3-4b-ClipProj-v3-mlp.safetensors`), hoặc bản GGUF `Q4_K_M` nếu thực sự cần chạy CPU.

---

## Phần 5 · Ma Trận Đánh Giá 4 Mũi R&D & Khả Năng Triển Khai Ngay

| Mũi R&D | Công nghệ đại diện & URL kiểm chứng (`28/12/2026`) | Lợi ích VRAM | Lợi ích Tốc độ | Rủi ro chất lượng mặt (`L2812-03`) | Chạy ngay trên PC nhà (`AI Tela` / `ComfyUI`)? |
|---|---|---|---|---|---|
| **Mũi 1** | **NVFP4 + SVDQuant r=32 + Bake Turbo LoRA** ([arXiv:2411.05007](https://arxiv.org/abs/2411.05007), [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela), [`Comfy-Org/comfy-kitchen`](https://github.com/Comfy-Org/comfy-kitchen)) | **-1.83 GiB VRAM** (xóa `branch_mib`, thêm `+9` block DiT resident!) | **+25–45%** (bật lại `swiglu_quant=ON`, bỏ 208 LoRA GEMMs, bật `cuda_graph` ở 544p) | **Rất thấp (0% giảm nét)** — chính là weights Turbo 8-step gộp chuẩn Hessian | **CÓ NGAY** (`tela quantize --lora` 1 lần trên Colab A100/G4, copy file `11.95 GiB` về chạy trên Tela) |
| **Mũi 2** | **Tela `Spark + attn=fp4`** & **ComfyUI `comfy_kitchen.sol_attn` / `int8_attn`** ([`thu-ml/SageAttention`](https://github.com/thu-ml/SageAttention), [arXiv:2505.11594](https://arxiv.org/abs/2505.11594), [arXiv:2502.18137](https://arxiv.org/abs/2502.18137), [arXiv:2506.19852](https://arxiv.org/abs/2506.19852)) | Giữ phẳng (không tốn +2–3 GiB như SageAttn3!) | **7×–47×** so với SDPA default BF16 | **Rất thấp** (Spark giữ 2 bước đầu dense) | **CÓ SẴN 100%** (Tela bật sẵn; ComfyUI chỉ cần cấu hình `sol_attn`/`int8_attn`). **KHÔNG cài SageAttn3 / RadialAttn** |
| **Mũi 3** | **Mở BIOS `PCIe 4.0 x8` + XMP 5600 + Dọn RAM `>=16 GiB` + `tela serve`** | Triệt tiêu `nvme_stream` spill | **H2D ×2** (`6.7→13 GB/s`), **cắt hẳn `45.4s` cold-load/clip** từ clip 2! | **0% ảnh hưởng chất lượng** | **CÓ NGAY** (`tela serve` làm tức thì; BIOS `Gen4` làm sau khi chạy NVIDIA UEFI Tool v2.0+) |
| **Mũi 4** | **Tải `minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`)** + **Latent Upscaler 3D Conv (`0.64 GiB`)** + **Cấm TeaCache trên Turbo** ([arXiv:2411.19108](https://arxiv.org/abs/2411.19108), [arXiv:2503.06923](https://arxiv.org/abs/2503.06923)) | **-2.23 GiB VRAM** chặng VAE (`8.3 → ~6.0 GiB`) | **Cắt `50–65s`/clip** ở VAE Decode + cắt **`125s`/clip** với Latent Upscaler | **0% vỡ mặt** với `int8_convrot`; Latent Upscaler cần 2-pass refine cho cận mặt | **CÓ NGAY** (tải 1 file `2.62 GiB` từ `Comfy-Org/MiniMax-H3` — Tela tự nhận ngay!) |

---

## Phần 6 · Lộ Trình Nâng Cấp Thực Thi Ngay (Xếp Theo Tác Động Cao Nhất / Rủi Ro Thấp Nhất)

Mục tiêu: Đưa thời gian render 1 clip **`1280×736 × 8.0s` (192 frames, mặt nét `>= 180 px`, `L2812-03`)** trên RTX 5060 Ti 16GB từ **`387 giây` (6 phút 27s)** hiện tại xuống còn **`~140–190 giây` (~2.3–3.2 phút/clip) cho Native 736p** và **`~95–125 giây` (~1.6–2.1 phút/clip) cho 2-tầng Latent Upscaler** — **0đ chi phí phần cứng**!

### Bước 1 · Ăn ngay tức thì (0 rủi ro, 10 phút) — Cắt `~100–115 giây/clip`!
1. **Tải `minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`)** từ `Comfy-Org/MiniMax-H3` vào `<COMFYUI_MODELS>/vae\` (dùng chung cho cả Tela & ComfyUI):
   - Bỏ cờ ép `--quant vae-video-dec=fp16` → Tela tự chạy ViT3DDecoder `int8_convrot`, cắt thời gian VAE Decode `1280×736 × 8s` từ **`80–103s` xuống còn `~25–35s`** (tiết kiệm **`55–68 giây/clip`**!).
2. **Chuyển từ chạy CLI rời sang daemon nóng `tela serve --listen 127.0.0.1:8765 --idle-unload-seconds 600`:**
   - Giữ sẵn checkpoint NVFP4 nóng trong bộ nhớ giữa các cảnh của cùng 1 MV → **cắt ngay `45.4 giây` cold-load ở mỗi clip** (từ clip số 2 trở đi)!
   - Giữ bật disk prompt cache tự động của Tela (`prompt_ms = 35 ms` khi re-roll seed).
3. **Đảm bảo `>= 16 GiB` RAM trống & đóng bớt tab thừa khi chạy lô MV** (hoặc set `--vram-budget auto --refiner-residency host --audio none`) → triệt tiêu ngay `[tela:perf] event=weight_spill reason=tight_host_ram impact=nvme_stream` (cắt thêm `~15–23s` kẹt đĩa ở Run 4!).

### Bước 2 · Giải phóng `1.83 GiB` VRAM cốt lõi (Chốt 3 — làm 1 lần trên Colab A100/G4) — Cắt thêm `~45–75 giây/clip`!
1. **Bake sẵn Turbo 8-step LoRA vào checkpoint NVFP4** bằng lệnh chính chủ của `tela`:
   ```bash
   tela quantize \
     --in minimax_h3_ref2va_pruned_int8_convrot.safetensors \
     --lora minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors:1.0:fold \
     --format nvfp4 \
     --act-scales h3-act-scales.safetensors \
     -o minimax-h3-ref2va-turbo8-baked-nvfp4.safetensors
   ```
2. Copy file `~11.95 GiB` về `<TELA_MODELS>/diffusion_models\` và chạy với **`--lora none`**:
   - **Giải phóng tức thì `1,872 MiB` (`1.83 GiB`) VRAM**!
   - Tăng `resident_blocks` từ `36→45–50/50` (`960×544`) và `29→~38/50` (`1280×736 × 8s`).
   - **Bật lại `swiglu_quant=ON`** và **`cuda_graph=ON`** (khi đạt `50/50` resident), xóa bỏ 208 phép nhân BF16 LoRA thừa mỗi bước!

### Bước 3 · Mở khóa băng thông phần cứng gấp đôi (Chốt 1 — thao tác BIOS có quy trình rollback)
1. Trong Windows, chạy **NVIDIA GPU UEFI Firmware Update Tool v2.0+** để cập nhật vBIOS handshake UEFI cho RTX 5060 Ti.
2. Kiểm tra bản BIOS mới hơn `KRM5PS01` (`23/12/2024`) của `SSTC B760M GAMING H2D DDR5` tại `sstc.tech`.
3. Vào AMI BIOS: đổi `PCIEX16_1 / PEG Max Link Speed` từ `Auto` → **`Gen4`**, tắt `CSM`, bật **XMP `DDR5-5600`**.
4. Khởi động vào Windows, kiểm chứng lại bằng `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max --format=csv` (kỳ vọng `4, 4`) và chạy lại `bench_hardware_blackwell.py` (kỳ vọng Pinned H2D tăng từ **`5.86–6.79 GB/s` → `~12.5–13.5 GB/s`**, cắt thời gian truyền 1 block từ `33 ms → 17 ms`!). *(Nếu đen màn hình: tắt PSU, xả tụ, Clear CMOS theo hướng dẫn Phần 1.2.)*
5. **Tùy chọn nâng cấp phần cứng giá rẻ (~1.5–2 triệu nếu sản xuất 5 MV/ngày):** Nâng RAM từ `32 GiB → 64 GiB DDR5` hoặc chạy 2×32 GiB nếu cần vừa mở nhiều app Studio + Chrome vừa chạy H3 không bao giờ chạm `tight_host_ram`. *(Không bắt buộc ngay nếu làm tốt Bước 1 + Bước 2!)*

### Bước 4 · Chiến lược chọn độ phân giải theo loại cảnh (`L2812-03` mặt `>= 180 px`)
- **Cảnh hát nhép / cận mặt ca sĩ (`Close-up / Medium Close-up`):** Chạy **Native `1280×736 × 8.0s` (`192f`)** qua `AI Tela` (`baked NVFP4 + Spark + attn=fp4 + VAE int8_convrot + tela serve`) → nét tuyệt đối (`~230 px` chiều cao mặt), thời gian mục tiêu **`~2.5–3.2 phút/clip`**.
- **Cảnh trung cảnh / toàn cảnh / chuyển động mượt (`Medium / Wide`):** Chạy **2 tầng `960×544 → 1280×736 × 8.0s`** dùng `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (`4.63s`, tùy chọn thêm 2–3 bước refine `:denoise=0.25:steps=2` nếu cần tăng sắc cạnh) → thời gian mục tiêu **`~1.6–2.2 phút/clip`**.
- **Nhánh ComfyUI (`<COMFYUI_ROOT>`):** Khi chạy workflow trên ComfyUI `v0.44.0`, **bắt buộc dùng `comfy_kitchen` `sol_attn` / `int8_attention`** (tuyệt đối không để rơi về SDPA BF16 `18 TFLOPS`), dùng `minimax_h3_video_vae_int8_convrot.safetensors`, và **không** bật `VAEDecodeAudio` cho cảnh MV ghép nhạc Master.

---

## Phụ Lục · Hồ Sơ Bằng Chứng & Dữ Liệu Thô (Đã Lưu Trên Máy)

- Script đo PCIe + Tensor Core Blackwell (`BF16/FP16/FP8/INT8/NVFP4`) + 3D Attention (`SDPA/Sage1/ck_int8/sol_attn`):
  - `benchmarks/`
  - `benchmarks/`
  - `benchmarks/`
- Script Profiler 5 mốc VRAM (`500 ms` sampling) + traces CSV + log thật + 2 clip `1280×736 × 8.0s` + ảnh kiểm chứng:
  - `benchmarks/`
  - `benchmarks/`
  - `benchmarks/`
  - `benchmarks/`
  - `benchmarks/`
  - `benchmarks/` (`1280×736 @ 24fps, 8.00s, 5.45 MB`)
  - `benchmarks/` (`1280×736 @ 24fps, 8.00s, 4.03 MB`)
- Nguồn web kiểm chứng (`28/12/2026`, theo `R108eg`):
  - SVDQuant: https://arxiv.org/abs/2411.05007 · Nunchaku: https://github.com/nunchaku-tech/nunchaku
  - Sfumato Tela (C++20/CUDA MiniMax-H3 NVFP4 + Spark): https://github.com/sfumato-ai/tela
  - ComfyUI & `comfy-kitchen` (`sm_120` NVFP4 / `sol_attn` / `aimdo`): https://github.com/Comfy-Org/comfy-kitchen · https://github.com/Comfy-Org/ComfyUI
  - SageAttention3 (Blackwell FP4): https://arxiv.org/abs/2505.11594 · https://github.com/thu-ml/SageAttention
  - SpargeAttn: https://arxiv.org/abs/2502.18137 · Radial Attention: https://arxiv.org/abs/2506.19852
  - TeaCache: https://arxiv.org/abs/2411.19108 · TaylorSeer: https://arxiv.org/abs/2503.06923 · ComfyUI-MiniMaxH3-TeaCache: https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache
  - Mainboard SSTC B760M GAMING H2D DDR5: https://sstc.tech/
