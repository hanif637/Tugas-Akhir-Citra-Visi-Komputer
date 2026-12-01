import os
import time
import glob
import inspect
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_uie


# ============================================================
# 1. AUTO-LOADER MODEL DARI model_uie.py
# ============================================================
def load_model_from_module(img_size=256):
    """Mencari otomatis kelas model utama (nn.Module dengan parameter terbanyak) di model_uie.py."""
    dummy = torch.zeros(1, 3, img_size, img_size)
    best_name, best_model, best_params = None, None, -1

    for name, obj in inspect.getmembers(model_uie, inspect.isclass):
        if obj.__module__ != model_uie.__name__:
            continue
        if not issubclass(obj, nn.Module) or "loss" in name.lower():
            continue
        try:
            instance = obj()
            instance.eval()
            n_params = sum(p.numel() for p in instance.parameters())
            if n_params == 0:
                continue
            with torch.no_grad():
                out = instance(dummy)
            if isinstance(out, torch.Tensor) and tuple(out.shape) == (1, 3, img_size, img_size):
                if n_params > best_params:
                    best_name, best_model, best_params = name, instance, n_params
        except Exception:
            continue

    if best_model is not None:
        print(f"[INFO] Model utama berhasil dimuat: {best_name} ({best_params:,} parameter)")
        return best_name, best_model

    raise RuntimeError(
        "Model utama dengan parameter > 0 tidak ditemukan otomatis di model_uie.py."
    )


# ============================================================
# 2. METRIK EVALUASI UIE: PSNR, SSIM, DAN UIQM
# ============================================================
def calc_psnr(img1_np, img2_np):
    """Menghitung PSNR (dB) untuk citra float [0, 1]."""
    mse = np.mean((img1_np - img2_np) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def _gaussian_window(window_size=11, sigma=1.5, channels=3):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def calc_ssim(img1_np, img2_np):
    """Menghitung SSIM standar (Wang et al., 2004) untuk citra float [0, 1]."""
    t1 = torch.from_numpy(img1_np).permute(2, 0, 1).unsqueeze(0).float()
    t2 = torch.from_numpy(img2_np).permute(2, 0, 1).unsqueeze(0).float()

    window = _gaussian_window(11, 1.5, channels=3)
    pad = 5

    mu1 = F.conv2d(t1, window, padding=pad, groups=3)
    mu2 = F.conv2d(t2, window, padding=pad, groups=3)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = F.conv2d(t1 * t1, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(t2 * t2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(t1 * t2, window, padding=pad, groups=3) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def _sobel_mag(channel):
    gx = (
        -channel[:-2, :-2] + channel[:-2, 2:]
        - 2 * channel[1:-1, :-2] + 2 * channel[1:-1, 2:]
        - channel[2:, :-2] + channel[2:, 2:]
    )
    gy = (
        -channel[:-2, :-2] - 2 * channel[:-2, 1:-1] - channel[:-2, 2:]
        + channel[2:, :-2] + 2 * channel[2:, 1:-1] + channel[2:, 2:]
    )
    return np.hypot(gx, gy)


def calc_uiqm(img_np):
    """
    Menghitung UIQM (Panetta et al., 2016) tanpa citra referensi:
    UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM
    Input: numpy array RGB rentang [0, 1], shape (H, W, 3).
    """
    img = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.float64)
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    # --- UICM (Colorfulness) ---
    rg = np.sort((R - G).ravel())
    yb = np.sort((0.5 * (R + G) - B).ravel())
    k = int(0.1 * len(rg))
    rg_t = rg[k:-k] if k > 0 else rg
    yb_t = yb[k:-k] if k > 0 else yb

    mu_rg, var_rg = np.mean(rg_t), np.var(rg_t)
    mu_yb, var_yb = np.mean(yb_t), np.var(yb_t)
    uicm = -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb)

    # --- UISM (Sharpness) ---
    block = 8
    def _eme(ch):
        edge = _sobel_mag(ch)
        gray_edge = edge * ch[1:-1, 1:-1]
        h, w = gray_edge.shape
        k1, k2 = h // block, w // block
        if k1 == 0 or k2 == 0:
            return 0.0
        total = 0.0
        for i in range(k1):
            for j in range(k2):
                patch = gray_edge[i*block:(i+1)*block, j*block:(j+1)*block]
                p_max, p_min = patch.max(), patch.min()
                if p_min > 0 and p_max > 0:
                    total += np.log(p_max / p_min)
        return (2.0 / (k1 * k2)) * total

    uism = 0.299 * _eme(R) + 0.587 * _eme(G) + 0.114 * _eme(B)

    # --- UIConM (Contrast) ---
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    h, w = gray.shape
    k1, k2 = h // block, w // block
    total_con = 0.0
    for i in range(k1):
        for j in range(k2):
            patch = gray[i*block:(i+1)*block, j*block:(j+1)*block]
            p_max, p_min = patch.max(), patch.min()
            top, bot = p_max - p_min, p_max + p_min
            if top > 0 and bot > 0:
                val = top / bot
                total_con += -val * np.log(val)
    uiconm = (1.0 / max(k1 * k2, 1)) * total_con

    uiqm = 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm
    return float(uiqm), float(uicm), float(uism), float(uiconm)


# ============================================================
# 3. PERSIAPAN CITRA SAMPEL (ASLI ATAU SINTETIS OTOMATIS)
# ============================================================
def prepare_sample_images(raw_dir="sample_images/raw", ref_dir="sample_images/ref", img_size=256):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)

    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    raw_files = []
    for ext in exts:
        raw_files.extend(glob.glob(os.path.join(raw_dir, ext)))
    raw_files = sorted(raw_files)

    if len(raw_files) == 0:
        print(f"[INFO] Belum ada gambar di '{raw_dir}'. Membuat 1 gambar sampel simulasi bawah air...")
        y, x = np.mgrid[0:img_size, 0:img_size] / float(img_size)
        # Simulasi citra bersih (objek terumbu + gradasi)
        clean = np.zeros((img_size, img_size, 3), dtype=np.float32)
        clean[:, :, 0] = 0.35 + 0.45 * np.sin(3 * np.pi * x) ** 2
        clean[:, :, 1] = 0.45 + 0.35 * np.cos(2 * np.pi * y) ** 2
        clean[:, :, 2] = 0.55 + 0.25 * (1.0 - y)
        # Simulasi degradasi bawah air (atenuasi kanal merah + kabut biru-kehijauan)
        raw = np.zeros_like(clean)
        raw[:, :, 0] = clean[:, :, 0] * 0.38 + 0.06
        raw[:, :, 1] = clean[:, :, 1] * 0.78 + 0.14
        raw[:, :, 2] = clean[:, :, 2] * 0.85 + 0.12

        raw_path = os.path.join(raw_dir, "simulasi_bawah_air.png")
        ref_path = os.path.join(ref_dir, "simulasi_bawah_air.png")
        Image.fromarray((np.clip(raw, 0, 1) * 255).astype(np.uint8)).save(raw_path)
        Image.fromarray((np.clip(clean, 0, 1) * 255).astype(np.uint8)).save(ref_path)
        raw_files = [raw_path]

    return raw_files


# ============================================================
# 4. UJI INFERENSI CITRA + EVALUASI METRIK + VISUALISASI
# ============================================================
def run_image_evaluation(model, raw_files, ref_dir="sample_images/ref", out_dir="results", img_size=256):
    os.makedirs(out_dir, exist_ok=True)
    records = []

    print("\n=== UJI CITRA & EVALUASI METRIK (PSNR / SSIM / UIQM) ===")
    for idx, raw_path in enumerate(raw_files, start=1):
        fname = os.path.basename(raw_path)
        raw_pil = Image.open(raw_path).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
        raw_np = np.asarray(raw_pil, dtype=np.float32) / 255.0

        inp_tensor = torch.from_numpy(raw_np).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            out_tensor = model(inp_tensor)
        out_np = out_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()

        # Simpan citra hasil
        out_img_path = os.path.join(out_dir, f"enhanced_{fname}")
        Image.fromarray((out_np * 255).astype(np.uint8)).save(out_img_path)

        # Hitung UIQM input vs output
        uiqm_in, _, _, _ = calc_uiqm(raw_np)
        uiqm_out, _, _, _ = calc_uiqm(out_np)

        # Cek apakah ada ground-truth (reference) dengan nama file sama
        ref_path = os.path.join(ref_dir, fname)
        psnr_val, ssim_val = None, None
        ref_np = None
        if os.path.exists(ref_path):
            ref_pil = Image.open(ref_path).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
            ref_np = np.asarray(ref_pil, dtype=np.float32) / 255.0
            psnr_val = calc_psnr(out_np, ref_np)
            ssim_val = calc_ssim(out_np, ref_np)

        # Simpan gambar perbandingan side-by-side
        cols = 3 if ref_np is not None else 2
        fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.2))
        axes[0].imshow(raw_np)
        axes[0].set_title(f"Input Bawah Air\nUIQM: {uiqm_in:.3f}")
        axes[0].axis("off")

        title_out = f"Output Model (Untrained)\nUIQM: {uiqm_out:.3f}"
        if psnr_val is not None:
            title_out += f" | PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f}"
        axes[1].imshow(out_np)
        axes[1].set_title(title_out)
        axes[1].axis("off")

        if ref_np is not None:
            uiqm_ref, _, _, _ = calc_uiqm(ref_np)
            axes[2].imshow(ref_np)
            axes[2].set_title(f"Referensi (Ground Truth)\nUIQM: {uiqm_ref:.3f}")
            axes[2].axis("off")

        plt.tight_layout()
        comp_path = os.path.join(out_dir, f"perbandingan_{idx}_{os.path.splitext(fname)[0]}.png")
        plt.savefig(comp_path, dpi=150)
        plt.close(fig)

        records.append((fname, uiqm_in, uiqm_out, psnr_val, ssim_val))
        psnr_str = f"{psnr_val:.2f} dB" if psnr_val is not None else "N/A (no ref)"
        ssim_str = f"{ssim_val:.4f}" if ssim_val is not None else "N/A (no ref)"
        print(
            f"[{idx}] {fname} | UIQM In: {uiqm_in:.3f} -> Out: {uiqm_out:.3f} | "
            f"PSNR: {psnr_str} | SSIM: {ssim_str}"
        )

    return records


# ============================================================
# 5. EKSPOR ONNX (FP32) & BENCHMARK EFISIENSI CPU (1 vs 4 THREAD)
# ============================================================
def export_and_benchmark(model, out_dir="results", img_size=256):
    import onnxruntime as ort

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "model_uie_fp32.onnx")
    dummy = torch.randn(1, 3, img_size, img_size)

    print("\n=== EKSPOR MODEL KE ONNX (FP32) ===")
    try:
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
        )

    pt_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
    total_params = sum(p.numel() for p in model.parameters())

    # Verifikasi konsistensi numerik PyTorch vs ONNX Runtime
    with torch.no_grad():
        pt_out = model(dummy).cpu().numpy()

    sess_verify = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess_verify.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    print(f"File ONNX tersimpan : {onnx_path}")
    print(f"Total Parameter     : {total_params:,} ({total_params / 1e6:.3f} M)")
    print(f"Ukuran PyTorch FP32 : {pt_size_mb:.2f} MB")
    print(f"Ukuran ONNX FP32    : {onnx_size_mb:.2f} MB")
    print(f"Selisih Numerik Maks: {max_diff:.2e} (valid jika < 1e-4)")

    print("\n=== BENCHMARK LATENSI CPU (1 THREAD vs 4 THREAD) ===")
    bench_results = {}

    # Benchmark PyTorch CPU
    for n_threads in (1, 4):
        torch.set_num_threads(n_threads)
        with torch.no_grad():
            for _ in range(2):
                _ = model(dummy)
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                _ = model(dummy)
                times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms = float(np.mean(times))
        fps = 1000.0 / lat_ms
        bench_results[f"PyTorch_{n_threads}T"] = (lat_ms, fps)
        print(f"PyTorch CPU ({n_threads} thread)      : {lat_ms:7.2f} ms | {fps:6.2f} FPS")

    # Benchmark ONNX Runtime CPU
    dummy_np = dummy.numpy()
    for n_threads in (1, 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

        for _ in range(3):
            _ = sess.run(None, {"input": dummy_np})
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = sess.run(None, {"input": dummy_np})
            times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms = float(np.mean(times))
        fps = 1000.0 / lat_ms
        bench_results[f"ONNX_{n_threads}T"] = (lat_ms, fps)
        print(f"ONNX Runtime CPU ({n_threads} thread) : {lat_ms:7.2f} ms | {fps:6.2f} FPS")

    # Simpan ringkasan angka untuk bahan tabel lampiran
    summary_path = os.path.join(out_dir, "ringkasan_benchmark.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=== RINGKASAN EVALUASI PROTOTIPE AWAL UIE ===\n")
        f.write(f"Total Parameter      : {total_params:,} ({total_params / 1e6:.3f} M)\n")
        f.write(f"Ukuran PyTorch FP32  : {pt_size_mb:.2f} MB\n")
        f.write(f"Ukuran ONNX FP32     : {onnx_size_mb:.2f} MB\n")
        f.write(f"Max Diff PT vs ONNX  : {max_diff:.2e}\n\n")
        for key, (lat_ms, fps) in bench_results.items():
            f.write(f"{key:18s} : {lat_ms:7.2f} ms | {fps:6.2f} FPS\n")

    print(f"\n[SELESAI] Semua hasil gambar, file ONNX, dan ringkasan tersimpan di folder '{out_dir}/'.")


if __name__ == "__main__":
    model_name, model = load_model_from_module(img_size=256)
    raw_files = prepare_sample_images(img_size=256)
    run_image_evaluation(model, raw_files, img_size=256)
    export_and_benchmark(model, img_size=256)