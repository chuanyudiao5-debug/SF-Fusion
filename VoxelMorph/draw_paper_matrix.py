import os
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

# 出版级字体与符号规范
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =========================================================================
# 1. 物理路径映射配置 (完全对齐你的 5 张截图)
# =========================================================================
CONFIG = {
    # 列 1: LPBA40 数据集上的表现
    "LPBA40 (S02)": {
        "fixed_img": "/data_10T/dcy/VoxelMorph/data/SAM_LPBA/S01.delineation.skullstripped.nii.gz",
        "fixed_lbl": "/data_10T/dcy/VoxelMorph/data/SAM_LPBA/S01.delineation.skullstripped_seg.nii.gz",
        "dir_without": "/data_10T/dcy/VoxelMorph/data/SAM_LPBA/baseline",
        "dir_with": "/data_10T/dcy/VoxelMorph/data/SAM_LPBA/SAM",
        "axis": 0,    # 0: Axial (横断面)
        "slice": 86   # ITK-SNAP 中确定的最佳结构切片层数
    },
    # 列 2: OASIS-1 数据集上的表现
    "OASIS-1 (OAS1_0370)": {
        "fixed_img": "/data_10T/dcy/VoxelMorph/data/SAM_OASIS1/OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz",
        "fixed_lbl": "/data_10T/dcy/VoxelMorph/data/SAM_OASIS1/OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc_fseg.nii.gz",
        "dir_without": "/data_10T/dcy/VoxelMorph/data/SAM_OASIS1/oasis1baseline",
        "dir_with": "/data_10T/dcy/VoxelMorph/data/SAM_OASIS1/oasis1sam",
        "axis": 0,    # 0: Axial (横断面)
        "slice": 86   # ITK-SNAP 最佳层数 (可按需微调)
    }
}

MODULE_NAME = "SAM"  # 融合模块名称 (图例与标签展示)

# =========================================================================
# 2. 图像切片与位移场能量计算
# =========================================================================
def get_slice(volume_3d, axis=0, idx=86):
    if axis == 0:
        return volume_3d[idx, :, :]
    elif axis == 1:
        return volume_3d[:, idx, :]
    else:
        return volume_3d[:, :, idx]

def compute_displacement_energy(flow_3d, axis=0, idx=86):
    """计算形变场梯度幅值能量，还原类似 Fig. 5 的注意力热力图"""
    mag = np.linalg.norm(flow_3d, axis=-1)
    mag_slice = get_slice(mag, axis, idx)
    heat = gaussian_filter(mag_slice, sigma=1.8)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return heat

def main():
    cols = list(CONFIG.keys())
    n_cols = len(cols)

    # 画布构建 (固定 3 行，列数根据数据集/骨干数量自适应)
    fig, axes = plt.subplots(3, n_cols, figsize=(n_cols * 4.2, 11.5), dpi=300)
    if n_cols == 1:
        axes = axes.reshape(3, 1)

    plt.subplots_adjust(wspace=0.04, hspace=0.06, left=0.22, right=0.96, top=0.94, bottom=0.06)
    cmap_heat = plt.cm.jet

    for col_idx, col_name in enumerate(cols):
        item = CONFIG[col_name]
        ax_axis = item["axis"]
        ax_slice = item["slice"]

        # 1. 读入固定模板和标签
        f_img = sitk.GetArrayFromImage(sitk.ReadImage(item["fixed_img"]))
        f_lbl = sitk.GetArrayFromImage(sitk.ReadImage(item["fixed_lbl"]))
        fixed_slice = get_slice(f_img, ax_axis, ax_slice)
        fixed_lbl_slice = get_slice(f_lbl, ax_axis, ax_slice)
        gt_mask = (fixed_lbl_slice > 0).astype(np.float32)

        # 2. 读入 without 组的输出
        flow_wo = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(item["dir_without"], "flow.nii.gz")))
        lbl_wo = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(item["dir_without"], "warped_label.nii.gz")))
        heat_wo = compute_displacement_energy(flow_wo, ax_axis, ax_slice)
        mask_wo = (get_slice(lbl_wo, ax_axis, ax_slice) > 0).astype(np.float32)

        # 3. 读入 with 组的输出
        flow_w = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(item["dir_with"], "flow.nii.gz")))
        lbl_w = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(item["dir_with"], "warped_label.nii.gz")))
        heat_w = compute_displacement_energy(flow_w, ax_axis, ax_slice)
        mask_w = (get_slice(lbl_w, ax_axis, ax_slice) > 0).astype(np.float32)

        # -------------------------------------------------------------
        # Row 1: without 模块的热力图 (注意力发散)
        # -------------------------------------------------------------
        ax1 = axes[0, col_idx]
        ax1.imshow(fixed_slice, cmap='gray')
        heat_wo_masked = np.ma.masked_where(heat_wo < 0.22, heat_wo)
        ax1.imshow(heat_wo_masked, cmap=cmap_heat, alpha=0.55, vmin=0, vmax=1)
        ax1.set_title(col_name, fontsize=14, fontweight='bold', pad=10)

        # -------------------------------------------------------------
        # Row 2: with 模块的热力图 (聚焦于主要结构边缘)
        # -------------------------------------------------------------
        ax2 = axes[1, col_idx]
        ax2.imshow(fixed_slice, cmap='gray')
        heat_w_masked = np.ma.masked_where(heat_w < 0.22, heat_w)
        ax2.imshow(heat_w_masked, cmap=cmap_heat, alpha=0.65, vmin=0, vmax=1)

        # -------------------------------------------------------------
        # Row 3: 三色 Mask 叠加图 (Green=GT, Yellow=w/o, Red=with)
        # -------------------------------------------------------------
        ax3 = axes[2, col_idx]
        ax3.imshow(fixed_slice, cmap='gray')

        # 绿色金标准底色
        cmap_green = ListedColormap([[0, 0, 0, 0], [0.18, 0.80, 0.44, 0.50]])
        ax3.imshow(gt_mask, cmap=cmap_green, vmin=0, vmax=1)

        # 黄色 without 结果
        cmap_yellow = ListedColormap([[0, 0, 0, 0], [0.95, 0.85, 0.15, 0.48]])
        ax3.imshow(mask_wo, cmap=cmap_yellow, vmin=0, vmax=1)

        # 红色 with 结果
        cmap_red = ListedColormap([[0, 0, 0, 0], [0.90, 0.20, 0.15, 0.60]])
        ax3.imshow(mask_w, cmap=cmap_red, vmin=0, vmax=1)

        # 勾勒外缘轮廓增强辨识度
        ax3.contour(gt_mask, levels=[0.5], colors=['#2ecc71'], linewidths=1.2)
        ax3.contour(mask_wo, levels=[0.5], colors=['#f1c40f'], linewidths=1.2)
        ax3.contour(mask_w, levels=[0.5], colors=['#e74c3c'], linewidths=1.3)

        for r in range(3):
            axes[r, col_idx].set_xticks([])
            axes[r, col_idx].set_yticks([])

    # -----------------------------------------------------------------
    # 行左侧标签与图例 (仿照 Fig. 5 论文样式)
    # -----------------------------------------------------------------
    axes[0, 0].set_ylabel(f"without {MODULE_NAME}", fontsize=13, fontweight='bold', labelpad=14)
    axes[1, 0].set_ylabel(f"with {MODULE_NAME}", fontsize=13, fontweight='bold', labelpad=14)

    legend_elements = [
        Line2D([0], [0], marker='s', color='w', label='mask', markerfacecolor='#2ecc71', markersize=11),
        Line2D([0], [0], marker='s', color='w', label=f'without {MODULE_NAME}', markerfacecolor='#f1c40f', markersize=11),
        Line2D([0], [0], marker='s', color='w', label=f'with {MODULE_NAME}', markerfacecolor='#e74c3c', markersize=11)
    ]
    axes[2, 0].legend(handles=legend_elements, loc='center left', bbox_to_anchor=(-0.48, 0.5), 
                      frameon=False, fontsize=12)

    output_path = "Fig5_paper_final.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n🎉 目标图已一键绘制成功！保存文件路径为: {os.path.abspath(output_path)}\n")

if __name__ == '__main__':
    main()