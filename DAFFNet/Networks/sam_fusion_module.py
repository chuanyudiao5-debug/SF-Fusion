import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. 基础核心组件
# =====================================================================
class SEBlock3D(nn.Module):

  def __init__(self, channels, reduction=16):
    super().__init__()
    hidden = max(channels // reduction, 4)
    self.avg_pool = nn.AdaptiveAvgPool3d(1)
    self.fc = nn.Sequential(
        nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
        nn.ReLU(inplace=False),
        nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
        nn.Sigmoid(),
    )

  def forward(self, x):
    return x * self.fc(self.avg_pool(x))


class FeatureAdapter3D(nn.Module):

  def __init__(self, in_channels_C, out_channels):
    super().__init__()
    concat_channels = 3 * in_channels_C
    self.fusion_conv = nn.Conv3d(
        in_channels=concat_channels, out_channels=out_channels, kernel_size=1
    )

  def forward(self, x):
    B, D, S, C, H, W = x.shape
    x = x.permute(0, 2, 3, 1, 4, 5).reshape(B, S * C, D, H, W)
    return self.fusion_conv(x)


class FusionBlock3D(nn.Module):

  def __init__(self, in_channels, out_channels, kernel_size=3):
    super().__init__()
    self.conv = nn.Conv3d(
        in_channels, out_channels, kernel_size=kernel_size, padding='same'
    )
    self.acti = nn.LeakyReLU(0.2, inplace=False)
    self.norm = nn.InstanceNorm3d(out_channels)

  def forward(self, x):
    return self.norm(self.acti(self.conv(x)))


# =====================================================================
# 2. SAM 多尺度特征自适应融合外挂模块
# =====================================================================
class SAMFeatureFusionModule(nn.Module):

  def __init__(self, enc_nf=[32, 32, 64], **kwargs):
    super().__init__()
    self.acti_fn = nn.LeakyReLU(0.2, inplace=False)

    # 3D 维度通道对齐器
    self.adapter_128 = FeatureAdapter3D(in_channels_C=32, out_channels=96)
    self.adapter_64 = FeatureAdapter3D(in_channels_C=64, out_channels=192)
    self.adapter_32 = FeatureAdapter3D(in_channels_C=256, out_channels=768)

    # Level 1 (Scale 1/2)
    self.se_sam_1 = SEBlock3D(channels=96 * 2, reduction=16)
    self.proj_1 = nn.Conv3d(96 * 2, enc_nf[0], kernel_size=1)
    self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
    self.spatial_gate_1 = nn.Sequential(
        nn.Conv3d(enc_nf[0], 1, kernel_size=3, padding=1, bias=False),
        nn.Sigmoid(),
    )
    self.fusion_1 = FusionBlock3D(
        in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3
    )

    # Level 2 (Scale 1/4)
    self.se_sam_2 = SEBlock3D(channels=192 * 2, reduction=16)
    self.proj_2 = nn.Conv3d(192 * 2, enc_nf[1], kernel_size=1)
    self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
    self.spatial_gate_2 = nn.Sequential(
        nn.Conv3d(enc_nf[1], 1, kernel_size=3, padding=1, bias=False),
        nn.Sigmoid(),
    )
    self.fusion_2 = FusionBlock3D(
        in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3
    )
    
    # Level 3 (Scale 1/8)
    self.se_sam_3 = SEBlock3D(channels=768 * 2, reduction=16)
    self.proj_3 = nn.Conv3d(768 * 2, enc_nf[2], kernel_size=1)
    self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
    self.spatial_gate_3 = nn.Sequential(
        nn.Conv3d(enc_nf[2], 1, kernel_size=3, padding=1, bias=False),
        nn.Sigmoid(),
    )
    self.fusion_3 = FusionBlock3D(
        in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3
    )

  def fuse_forward(
      self,
      R_i,
      m_feat,
      f_feat,
      se_sam,
      proj_layer,
      norm_sam,
      spatial_gate_layer,
      fusion_layer,
  ):
    target_size = R_i.shape[2:]

    m_resized = F.interpolate(
        m_feat, size=target_size, mode='trilinear', align_corners=True
    )
    f_resized = F.interpolate(
        f_feat, size=target_size, mode='trilinear', align_corners=True
    )
    sam_concat = torch.cat([m_resized, f_resized], dim=1)

    sam_weighted = se_sam(sam_concat)
    S_joint = proj_layer(sam_weighted)
    S_joint = norm_sam(self.acti_fn(S_joint))
    S_joint = S_joint * spatial_gate_layer(S_joint)

    x = torch.cat([R_i, S_joint], dim=1)
    return fusion_layer(x)

  def forward(self, Renc, moving_feats, fixed_feats):
    m_feat_128, m_feat_64, m_feat_32 = moving_feats
    f_feat_128, f_feat_64, f_feat_32 = fixed_feats

    m_128 = self.adapter_128(m_feat_128)
    m_64 = self.adapter_64(m_feat_64)
    m_32 = self.adapter_32(m_feat_32)

    f_128 = self.adapter_128(f_feat_128)
    f_64 = self.adapter_64(f_feat_64)
    f_32 = self.adapter_32(f_feat_32)

    fused_Renc = list(Renc)

    fused_Renc[1] = self.fuse_forward(
        fused_Renc[1],
        m_128,
        f_128,
        self.se_sam_1,
        self.proj_1,
        self.norm_sam_1,
        self.spatial_gate_1,
        self.fusion_1,
    )
    fused_Renc[2] = self.fuse_forward(
        fused_Renc[2],
        m_64,
        f_64,
        self.se_sam_2,
        self.proj_2,
        self.norm_sam_2,
        self.spatial_gate_2,
        self.fusion_2,
    )
    fused_Renc[3] = self.fuse_forward(
        fused_Renc[3],
        m_32,
        f_32,
        self.se_sam_3,
        self.proj_3,
        self.norm_sam_3,
        self.spatial_gate_3,
        self.fusion_3,
    )

    return fused_Renc