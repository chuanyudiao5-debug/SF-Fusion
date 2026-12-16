import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
np.bool = bool 

# python imports
import os
import glob
import sys
import argparse
import re
import time 

# external imports
import torch
import SimpleITK as sitk

# internal imports
import write_excel
from STN import SpatialTransformer
from models import VxmDense_2
import loss_my

# 对 HD95 (metrics) 进行安全导入容错
try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。\n")

# 🌟 安全写入 Excel：若文件不存在则自动新建，存在则追加
def safe_write_excel_append(path, value, sheet_name="sheet1"):
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    if not os.path.exists(path):
        write_excel.write_excel_xls(path, sheet_name, value)
    else:
        write_excel.write_excel_xls_append(path, value)

# 本地 Dice 计算函数
def Dice_local(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))
    if len(labels) == 0:
        return 0.0
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom
    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)

def find_file_in_candidates(candidate_paths):
    for p in candidate_paths:
        if os.path.exists(p):
            return p
    return None

def load_feature_tuple(feature_dir, sub_name, device):
    p_128 = os.path.join(feature_dir, sub_name + '_fused_128.pt')
    p_64  = os.path.join(feature_dir, sub_name + '_fused_64.pt')
    p_32  = os.path.join(feature_dir, sub_name + '_src_32.pt')

    f_128 = torch.load(p_128, map_location='cpu').float().to(device)
    f_64  = torch.load(p_64, map_location='cpu').float().to(device)
    f_32  = torch.load(p_32, map_location='cpu').float().to(device)

    if f_128.shape[0] == 1 and f_128.dim() > 5: f_128 = f_128.squeeze(0)
    if f_64.shape[0] == 1 and f_64.dim() > 5:   f_64 = f_64.squeeze(0)
    if f_32.shape[0] == 1 and f_32.dim() > 5:   f_32 = f_32.squeeze(0)

    return (f_128.unsqueeze(0), f_64.unsqueeze(0), f_32.unsqueeze(0))

def get_oasis3_subjects(oasis3_root):
    img_dir = os.path.join(oasis3_root, "image")
    label_dir = os.path.join(oasis3_root, "label")
    
    all_imgs = glob.glob(os.path.join(img_dir, "*.nii*"))
    root_imgs = glob.glob(os.path.join(oasis3_root, "*.nii*"))
    root_imgs = [f for f in root_imgs if not ('_fseg' in os.path.basename(f))]
    all_imgs = sorted(list(set(all_imgs + root_imgs)))

    subjects = {}
    for img_p in all_imgs:
        base = os.path.basename(img_p).replace('.nii.gz', '').replace('.nii', '')
        candidates = [
            os.path.join(label_dir, f"{base}_fseg.nii.gz"),
            os.path.join(label_dir, f"{base}.nii.gz"),
            os.path.join(label_dir, f"{base}_fseg.nii"),
            os.path.join(label_dir, f"{base}.nii"),
            os.path.join(os.path.dirname(img_p), f"{base}_fseg.nii.gz"),
            os.path.join(os.path.dirname(img_p), f"{base}_fseg.nii")
        ]
        lbl_p = find_file_in_candidates(candidates)
        if lbl_p is not None:
            subjects[base] = {'img': img_p, 'label': lbl_p}
        else:
            print(f"⚠️ 找不到标签，跳过: {base}")
    return subjects

def test(get_models, args):  
    os.makedirs(args.test_result, exist_ok=True)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    subjects = get_oasis3_subjects(args.oasis3_root)
    print(f"共识别到有效配对样本: {len(subjects)} 个")

    base_atlas = args.atlas_name.replace('.nii.gz', '').replace('.nii', '')
    if base_atlas not in subjects:
        raise ValueError(f"错误：未能找到指定的固定模板图: {args.atlas_name}")
        
    task_pairs = [(mov_k, base_atlas) for mov_k in subjects.keys() if mov_k != base_atlas]
    print(f">>> 模式: 单模板固定配准 (Atlas: {base_atlas}), 总配准对数: {len(task_pairs)}")

    sample_img = sitk.ReadImage(subjects[list(subjects.keys())[0]]['img'])
    vol_size = sitk.GetArrayFromImage(sample_img).shape

    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'(\d+)\.pth$', x).group(1)) if re.search(r'(\d+)\.pth$', x) else 0)
    
    with torch.no_grad():
        for current_model in sorted_models:
            print('\n' + '='*50)
            print('当前测试模型: ', current_model)
            print('='*50)
            
            Registrationnet = VxmDense_2(
                vol_size,
                wo_FeatureAdapter3D=False,
                wo_CSRM0=False,
                wo_CSRM1=False,
                wo_APLB=False
            ).to(device)
            
            ckpt = torch.load(current_model, map_location=device)
            if isinstance(ckpt, dict) and 'state_dict' in ckpt:
                Registrationnet.load_state_dict(ckpt['state_dict'])
            else:
                Registrationnet.load_state_dict(ckpt)
            
            STN_label = SpatialTransformer(mode='nearest').to(device)
            Registrationnet.eval()
            STN_label.eval()

            # 指标记录池
            DSC, csf, gm, wm = [], [], [], []
            ASSD_all, assd_csf, assd_gm, assd_wm = [], [], [], []
            HD95_all, hd_csf, hd_gm, hd_wm = [], [], [], []
            jacob, Runtime_result = [], []

            for idx, (mov_name, fix_name) in enumerate(task_pairs):
                fix_img_sitk = sitk.ReadImage(subjects[fix_name]['img'])
                input_fixed = torch.from_numpy(sitk.GetArrayFromImage(fix_img_sitk)[np.newaxis, np.newaxis, ...]).to(device).float()
                fixed_label_np = sitk.GetArrayFromImage(sitk.ReadImage(subjects[fix_name]['label']))[np.newaxis, np.newaxis, ...]

                mov_img_sitk = sitk.ReadImage(subjects[mov_name]['img'])
                input_moving = torch.from_numpy(sitk.GetArrayFromImage(mov_img_sitk)[np.newaxis, np.newaxis, ...]).to(device).float()
                input_label = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(subjects[mov_name]['label']))[np.newaxis, np.newaxis, ...]).to(device).float()

                fixed_feats = load_feature_tuple(args.feature_dir, fix_name, device)
                moving_feats = load_feature_tuple(args.feature_dir, mov_name, device)

                t_start = time.time()
                x_in = torch.cat((input_moving, input_fixed), dim=1)
                Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                t_end = time.time() - t_start

                pred_label = STN_label(input_label, Flow)
                pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()

                # 1. 计算 DSC (%)
                dice_raw = Dice_local(fixed_label_np[0, 0, ...], pred_label_np, labels=[1, 2, 3])
                dice_pct = [d * 100 for d in dice_raw]

                # 2. 计算 HD95
                if has_hd95:
                    hd_res = hd95(pred_label_np, fixed_label_np[0, 0, ...]) 
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
                else:
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = 0.0, 0.0, 0.0, 0.0

                # 3. 计算 ASSD
                assd_res = loss_my.mutil_ASSD(pred_label_np, fixed_label_np[0, 0, ...]) 
                
                # 4. 计算折叠率 (NJD %)
                flow_np = Flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
                njd_pct = loss_my.Get_Ja(flow_np) * 100

                # 🌟 单条结果完整打印（包含折叠率 NJD）
                print(f"[{idx+1}/{len(task_pairs)}] {mov_name[:12]} -> {fix_name[:12]} | "
                      f"Mean DSC: {np.mean(dice_pct):.2f}% | CSF: {dice_pct[0]:.2f}%, GM: {dice_pct[1]:.2f}%, WM: {dice_pct[2]:.2f}% | "
                      f"ASSD: {assd_res[0][3]:.4f} | NJD: {njd_pct:.4f}% | Time: {t_end:.3f}s", flush=True)

                DSC.append(dice_pct)
                csf.append(dice_pct[0])
                gm.append(dice_pct[1])
                wm.append(dice_pct[2])

                assd_csf.append(assd_res[0][0])
                assd_gm.append(assd_res[0][1])
                assd_wm.append(assd_res[0][2])
                ASSD_all.append(assd_res[0][3])

                hd_csf.append(hd_csf_val)
                hd_gm.append(hd_gm_val)
                hd_wm.append(hd_wm_val)
                HD95_all.append(hd_mean_val)

                jacob.append(njd_pct)
                Runtime_result.append(t_end)

            # 🌟 无论写表是否成功，均先输出完整终端统计
            print('\n' + '='*30 + ' OASIS-3 泛化测试总体汇总 ' + '='*30)
            print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC), np.std(DSC)))
            print('Overall ASSD : {:.3f} ({:.3f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
            if has_hd95:
                print('Overall HD95 : {:.3f} ({:.3f})'.format(np.mean(HD95_all), np.std(HD95_all)))
            print('-'*80)
            print('DSC (%)  -> CSF: {:.2f}% ({:.2f}%) | GM: {:.2f}% ({:.2f}%) | WM: {:.2f}% ({:.2f}%)'.format(
                np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)
            ))
            print('ASSD     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)
            ))
            if has_hd95:
                print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                    np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)
                ))
            print('-'*80)
            print('🌟 折叠率 NJD (%) -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
            print('Runtime          -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
            print('='*80 + '\n')

            # 安全写入 Excel
            b = [[
                current_model,
                np.mean(DSC), np.std(DSC),
                np.mean(csf), np.std(csf),
                np.mean(gm), np.std(gm),
                np.mean(wm), np.std(wm),
                np.mean(ASSD_all), np.std(ASSD_all),
                np.mean(assd_csf), np.std(assd_csf),
                np.mean(assd_gm), np.std(assd_gm),
                np.mean(assd_wm), np.std(assd_wm),
                np.mean(HD95_all), np.std(HD95_all),
                np.mean(hd_csf), np.std(hd_csf),
                np.mean(hd_gm), np.std(hd_gm),
                np.mean(hd_wm), np.std(hd_wm),
                np.mean(jacob), np.std(jacob),
                np.mean(Runtime_result), np.std(Runtime_result)
            ]]

            try:
                safe_write_excel_append(args.excel_path, b)
                print(f"Results appended to: {args.excel_path}")
            except Exception as e:
                print(f"⚠️ 写入 Excel 出错: {e}，但终端统计已完整展示。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OASIS-3 Generalization Test with SAM & VoxelMorph")
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--oasis3_root", type=str, help="OASIS3 根目录", dest="oasis3_root", default="/data_10T/dcy/data/OASIS3")
    parser.add_argument("--feature_dir", type=str, help="大模型特征池路径", dest="feature_dir", default="/data_10T/dcy/data/OASIS3/OASIS3_Features")
    parser.add_argument("--atlas_name", type=str, help="固定 Atlas 文件名", dest="atlas_name", default="OAS30981_MR_d0074-reorient-n3-stripped-n3.nii.gz")
    
    parser.add_argument("--model_dir", type=str, help="模型权重目录", dest="model_dir", default="model/VoxelMorph_with_SAM/OASIS1_Atlas_0457_FullModel")
    parser.add_argument("--test_result", type=str, help="结果输出目录", dest="test_result", default="data/SAM_OASIS3_VM_Generalization")
    parser.add_argument("--excel_path", type=str, help="Excel 统计表输出路径", dest="excel_path", default="/data_10T/dcy/VoxelMorph/new_excel/OASIS3_VM_SAM_Generalization.xlsx")

    args = parser.parse_args()

    model_dir_path = args.model_dir if args.model_dir.endswith('/') else args.model_dir + '/'
    get_models = glob.glob(model_dir_path + '210.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir_path + '300.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir_path + '*.pth')

    test(get_models, args)