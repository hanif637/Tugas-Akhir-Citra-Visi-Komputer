import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class RGBToHSV(nn.Module):
    """
    Konversi diferensiabel RGB [0, 1] -> HSV [0, 1].
    Memungkinkan pelatihan end-to-end pada cabang ruang warna kedua.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        max_c, argmax_c = rgb.max(dim=1, keepdim=True)
        min_c, _ = rgb.min(dim=1, keepdim=True)
        delta = max_c - min_c

        v = max_c
        s = delta / (max_c + self.eps)

        h = torch.zeros_like(max_c)
        mask = delta > self.eps
        r_mask = (argmax_c == 0) & mask
        g_mask = (argmax_c == 1) & mask
        b_mask = (argmax_c == 2) & mask

        h = torch.where(r_mask, ((g - b) / (delta + self.eps)) % 6.0, h)
        h = torch.where(g_mask, ((b - r) / (delta + self.eps)) + 2.0, h)
        h = torch.where(b_mask, ((r - g) / (delta + self.eps)) + 4.0, h)
        h = h / 6.0

        return torch.cat([h, s, v], dim=1)


class DualColorSpaceAttention(nn.Module):
    """
    Modul Dual Color-Space Attention (DCSA):
    Memadukan ekstraksi fitur RGB (koreksi atenuasi kanal merah/biru-hijau)
    dan HSV (pemisahan warna/saturasi dan kecerahan) menggunakan
    channel attention dan spatial attention ringan.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.rgb2hsv = RGBToHSV()
        self.rgb_proj = nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False)
        self.hsv_proj = nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False)

        # Channel attention lintas ruang warna
        self.ch_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels * 2, kernel_size=1),
            nn.Sigmoid()
        )

        # Spatial attention untuk menangani iluminasi non-uniform bawah air
        self.sp_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        x_hsv = self.rgb2hsv(x_rgb)
        f_rgb = self.rgb_proj(x_rgb)
        f_hsv = self.hsv_proj(x_hsv)

        cat_feat = torch.cat([f_rgb, f_hsv], dim=1)
        weighted = cat_feat * self.ch_attn(cat_feat)

        avg_map = weighted.mean(dim=1, keepdim=True)
        max_map, _ = weighted.max(dim=1, keepdim=True)
        sp_w = self.sp_attn(torch.cat([avg_map, max_map], dim=1))

        return self.fuse(weighted * sp_w)


class DepthwiseSeparableConv(nn.Module):
    """Cabang lokal CNN ringan untuk ekstraksi tekstur, tepi, dan detail halus."""
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size,
                padding=kernel_size // 2, groups=channels, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightSSM2D(nn.Module):
    """
    Aproksimasi Pure-PyTorch untuk 2D Selective State Space (Vision Mamba)
    dengan kompleksitas linear O(N) melalui pemindaian aksial bidireksional
    berbasis step-size (dt) yang bergantung pada input (input-dependent gating).

    Catatan pengembangan lanjutan:
    Pada tahap pelatihan GPU penuh / deployment TensorRT, fungsi `_selective_scan_1d`
    dapat diganti dengan CUDA kernel `mamba_ssm.ops.selective_scan_interface`
    atau parallel scan untuk percepatan real-time di perangkat edge.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.in_proj = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        # Proyeksi parameter selektif (delta) untuk sumbu vertikal & horizontal
        self.dt_proj_h = nn.Conv2d(channels, channels, kernel_size=1)
        self.dt_proj_w = nn.Conv2d(channels, channels, kernel_size=1)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)

    def _selective_scan_1d(self, u: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # u, dt: (B_eff, C, L) -> Recurrence: h_t = exp(-dt_t)*h_{t-1} + (1 - exp(-dt_t))*u_t
        decay = torch.exp(-F.softplus(dt))
        inp = (1.0 - decay) * u

        # Forward scan
        h_fwd = []
        state = torch.zeros_like(u[:, :, 0])
        for t in range(u.shape[-1]):
            state = decay[:, :, t] * state + inp[:, :, t]
            h_fwd.append(state)
        y_fwd = torch.stack(h_fwd, dim=-1)

        # Backward scan
        h_bwd = []
        state = torch.zeros_like(u[:, :, 0])
        for t in range(u.shape[-1] - 1, -1, -1):
            state = decay[:, :, t] * state + inp[:, :, t]
            h_bwd.append(state)
        h_bwd.reverse()
        y_bwd = torch.stack(h_bwd, dim=-1)

        return 0.5 * (y_fwd + y_bwd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_norm = self.norm(x)
        u, gate = self.in_proj(x_norm).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))

        dt_h = self.dt_proj_h(u)
        dt_w = self.dt_proj_w(u)

        # Scan horizontal sepanjang W: (B*H, C, W)
        u_w = u.permute(0, 2, 1, 3).reshape(B * H, C, W)
        dt_w_flat = dt_w.permute(0, 2, 1, 3).reshape(B * H, C, W)
        y_w = self._selective_scan_1d(u_w, dt_w_flat).reshape(B, H, C, W).permute(0, 2, 1, 3)

        # Scan vertikal sepanjang H: (B*W, C, H)
        u_h = y_w.permute(0, 3, 1, 2).reshape(B * W, C, H)
        dt_h_flat = dt_h.permute(0, 3, 1, 2).reshape(B * W, C, H)
        y_hw = self._selective_scan_1d(u_h, dt_h_flat).reshape(B, W, C, H).permute(0, 2, 3, 1)

        out = y_hw * F.silu(gate)
        return self.out_proj(out)


class HybridMambaCNNBlock(nn.Module):
    """
    Blok Inti Hybrid Mamba-CNN:
    Membagi kanal secara paralel ke cabang CNN (fitur lokal) dan cabang SSM/Mamba
    (konteks global), lalu menggabungkannya dengan koneksi residual.
    """
    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        self.local_branch = DepthwiseSeparableConv(half)
        self.global_branch = LightweightSSM2D(channels - half)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_local, x_global = torch.chunk(x, 2, dim=1)
        f_local = self.local_branch(x_local)
        f_global = self.global_branch(x_global)
        return x + self.fuse(torch.cat([f_local, f_global], dim=1))


class LightHybridMambaUIE(nn.Module):
    """
    Arsitektur Utama: Lightweight Hybrid Mamba-CNN dengan Dual Color-Space Attention
    untuk Peningkatan Kualitas Citra Bawah Air pada Perangkat Edge.
    """
    def __init__(self, base_ch: int = 24):
        super().__init__()
        self.dcsa = DualColorSpaceAttention(base_ch)

        # Encoder
        self.enc1 = HybridMambaCNNBlock(base_ch)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)

        self.enc2 = HybridMambaCNNBlock(base_ch * 2)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.bottleneck = HybridMambaCNNBlock(base_ch * 4)

        # Decoder
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2_proj = nn.Conv2d(base_ch * 4 + base_ch * 2, base_ch * 2, kernel_size=1)
        self.dec2 = HybridMambaCNNBlock(base_ch * 2)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1_proj = nn.Conv2d(base_ch * 2 + base_ch, base_ch, kernel_size=1)
        self.dec1 = HybridMambaCNNBlock(base_ch)

        # Residual Refinement Head
        self.head = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.dcsa(x)
        e1 = self.enc1(s0)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        d2 = self.dec2(self.dec2_proj(torch.cat([self.up2(b), e2], dim=1)))
        d1 = self.dec1(self.dec1_proj(torch.cat([self.up1(d2), e1], dim=1)))

        residual = self.head(d1)
        return torch.clamp(x + residual, 0.0, 1.0)


class UnderwaterEnhancementLoss(nn.Module):
    """Fungsi Loss Gabungan: Charbonnier Loss + Color Consistency Loss."""
    def __init__(self, eps: float = 1e-3, color_weight: float = 0.2):
        super().__init__()
        self.eps = eps
        self.color_weight = color_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        charb_loss = torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))

        mean_pred = pred.mean(dim=[2, 3])
        mean_target = target.mean(dim=[2, 3])
        color_loss = F.l1_loss(mean_pred, mean_target)

        return charb_loss + self.color_weight * color_loss


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightHybridMambaUIE(base_ch=24).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = (total_params * 4) / (1024 ** 2)

    dummy_in = torch.rand(1, 3, 256, 256, device=device)
    dummy_gt = torch.rand(1, 3, 256, 256, device=device)

    # Uji Forward & Profil Inferensi Awal
    model.eval()
    with torch.no_grad():
        _ = model(dummy_in)  # warm-up
        t0 = time.time()
        out = model(dummy_in)
        latency_ms = (time.time() - t0) * 1000

    # Uji 1 Langkah Training (Verifikasi Aliran Gradien)
    model.train()
    criterion = UnderwaterEnhancementLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pred = model(dummy_in)
    loss = criterion(pred, dummy_gt)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Device           : {device}")
    print(f"Input / Output   : {tuple(dummy_in.shape)} -> {tuple(out.shape)}")
    print(f"Total Parameters : {total_params:,} ({total_params / 1e6:.3f} M)")
    print(f"Model Size (FP32): {model_size_mb:.2f} MB")
    print(f"Inference Latency: {latency_ms:.2f} ms")
    print(f"Sample Train Loss: {loss.item():.4f}")