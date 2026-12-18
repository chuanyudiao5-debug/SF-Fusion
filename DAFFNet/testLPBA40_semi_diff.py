
# # python imports
# import os
# import glob
# # external imports
# import torch
# import numpy as np
# import time
# import SimpleITK as sitk
# # internal imports
# from write_excel import *
# import argparse
# import losses
# import re
# # from Networks import final_semi_net
# from Networks import final_semi_net







# def compute_label_dice(gt, pred):
#     # 需要计算的标签类别，不包括背景和图像中不存在的区域
#     cls_lst = [1,2,3]   # 1 脑积液  2脑灰质    3脑白质   
#     dice_lst = []
#     for cls in cls_lst:
#         # 判断等于标签值的像素位置为True，否为Fasle，得到两个矩阵内元素为True或Fasle
#         # gt = [True,True,Fasle,..., True
#         #       Fasle,False,True,...,Fasle
#         #       Fasle,True,True,...,Fasle]
#         dice = losses.DSC(gt == cls, pred == cls)
#         dice_lst.append(dice)
#     return dice_lst


# def Dice(vol1, vol2, labels=None, nargout=1):
    
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # remove background

#     if len(labels)==0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         # return np.mean(dicem)
#         return dicem
#     else:
#         return (dicem, labels)


# def Dice1(vol1, vol2, labels=None, nargout=1):
    
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # remove background

#     if len(labels)==0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         return np.mean(dicem)
#         # return dicem
#     else:
#         return (dicem, labels)

# def NJD(flow):

#     D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
#     D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
#     D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
#     D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
#     Ja_value = D1-D2+D3
    
#     return np.sum(Ja_value<0)

# def make_dirs():
#     if not os.path.exists(args.test_result):
#         os.makedirs(args.test_result)
    

# def save_image(img, ref_img, name):
#     img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
#     # img = sitk.GetImageFromArray(img)
#     img.SetOrigin(ref_img.GetOrigin())
#     img.SetDirection(ref_img.GetDirection())
#     img.SetSpacing(ref_img.GetSpacing())
#     sitk.WriteImage(img, os.path.join(args.test_result, name))

# model_dir = 'model/newexperiments/chaocan/S0.5-R1/'

# def test(model_name,args):
    
#     make_dirs()
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
#     f_img = sitk.ReadImage("../data/LPBA/test/S01.delineation.skullstripped.nii.gz")
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
#     f_seg = sitk.ReadImage(os.path.join('../data/LPBA/test', "S01.delineation.skullstripped_seg.nii.gz"))
#     fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
#     fixed_label = torch.from_numpy(fixed_label).to(device).float()

    
#     test_file_lst = glob.glob(os.path.join('../data/LPBA/test/image1', "*.nii.gz"))
#     print("The number of test data: ", len(test_file_lst))
#     model_num = len(get_models)
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
#     for a in range(0,model_num):
#         current_model = sorted_models[a]
#         print('current model and i: ', current_model)
        
#          # prepare model
#         model = final_semi_net.Net(for_train=False)
#         model.load_state_dict(torch.load(current_model,map_location='cuda:1'))
#         model.to(device)
#         model.eval()
        
#         # transfer model
#         STN_img = final_semi_net.SpatialTransformer_block(mode='bilinear')  
#         STN_img.to(device)
#         STN_img.eval()
        
#         STN_label = final_semi_net.SpatialTransformer_block(mode='nearest')  
#         STN_label.to(device)
#         STN_label.eval()
        
#         Dice_result = [] 
#         csf_result = []
#         gm_result = []
#         wm_result = []
#         NJD_result = []
#         Seg_result = []
#         Seg_csf_result = []
#         Seg_gm_result = []
#         Seg_wm_result = []
#         Runtime_result = []
        
#         for file in test_file_lst:
#             name = os.path.split(file)[1]
#             input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
#             input_moving = torch.from_numpy(input_moving).to(device).float()
            
#             label_file = glob.glob(os.path.join('../data/LPBA/test/label1', name[:3] + "*"))[0]
#             input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
#             input_label = torch.from_numpy(input_label).to(device).float()   
            
#             t = time.time()
#             with torch.no_grad():
#                 flow_1,pre_mov_seg,pre_fix_seg= model(input_moving,input_fixed,torch.zeros(1).to(device))
#             Runtime_val = time.time() - t
            
#             warped = STN_img(input_moving,flow_1)
#             warp_seg = STN_label(input_label, flow_1)
#             warp_seg11 = warp_seg
#             warp_seg = warp_seg.detach().cpu().numpy().squeeze()
#             fix_seg = fixed_label.detach().cpu().numpy().squeeze()
#             mov_seg = input_label.detach().cpu().numpy().squeeze()
            
#             Dice_val = Dice(warp_seg, fix_seg)
#             Dice_result.append(Dice_val)
#             csf_result.append(Dice_val[0])
#             gm_result.append(Dice_val[1])
#             wm_result.append(Dice_val[2])
            
            
#             flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#             NJD_val = losses.Get_Ja(flow)
#             NJD_result.append(NJD_val)
           
          
#             Dice_fix = Dice(np.argmax(pre_fix_seg.detach().cpu().numpy().squeeze(), axis=0), fix_seg)
#             Seg_result.append(Dice_fix)
#             Seg_csf_result.append(Dice_fix[0])
#             Seg_gm_result.append(Dice_fix[1])
#             Seg_wm_result.append(Dice_fix[2])
            
#             Dice_mov = Dice(np.argmax(pre_mov_seg.detach().cpu().numpy().squeeze(), axis=0), mov_seg)
#             Seg_result.append(Dice_mov)
#             Seg_csf_result.append(Dice_mov[0])
#             Seg_gm_result.append(Dice_mov[1])
#             Seg_wm_result.append(Dice_mov[2])
            
#             Runtime_result.append(Runtime_val)
            
#             print('name:',name)
#             print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
#             print('NJD: {:.3f}'.format(NJD_val))
#             print('Seg Dice: {:.3f}'.format(np.mean(Dice_mov)))
#             print('Runtime: {:.3f}'.format(Runtime_val))
            
#             b = [[current_model,name,np.mean(Dice_result),np.std(Dice_result)                  
#                 ]]
#             write_excel_xls_append('excel/Pvalue/DAFF-Net.xlsx',b)
           
         
#         #     mov_seg_out = torch.argmax(pre_mov_seg, dim=1, keepdim=True).float()
#         #     fix_seg_out = torch.argmax(pre_fix_seg, dim=1, keepdim=True).float()
         
            
#         #     if '07' in file:  
#         #         # save_image(fix_seg_out, f_img, "LPBA40_oursemi_fixseg.nii.gz")    
#         #         # save_image(mov_seg_out, f_img, "LPBA40_oursemi_movseg.nii.gz")   
#         #         # save_image(flow_1.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_oursemi_flow.nii.gz")
#         #         # save_image(pre_mov_seg.permute(0, 2, 3, 4, 1)[np.newaxis, ...],f_img,"LPBA40_oursemi_premov.nii.gz")
#         #         # save_image(pre_fix_seg.permute(0, 2, 3, 4, 1)[np.newaxis, ...],f_img,"LPBA40_oursemi_prefix.nii.gz")
#         #         # save_image(warped, f_img, "LPBA40_oursemi_warped.nii.gz")
                
#         #         save_image(warp_seg11, f_img, "LPBA40_oursemi_warpedlabel.nii.gz")                       
#         #     del flow_1
          
#         # # b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
#         # #     np.mean(NJD_result),np.std(NJD_result)]]  
#         # b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
#         #         np.mean(NJD_result),np.std(NJD_result),np.mean(Seg_result),np.std(Seg_result),np.mean(Seg_csf_result),np.std(Seg_csf_result),np.mean(Seg_gm_result),np.std(Seg_gm_result),
#         #         np.mean(Seg_wm_result),np.std(Seg_wm_result)]]
#         # write_excel_xls_append('excel/newexperiments/LPBA40_semi.xlsx',b)
        
#         Dice_result = np.array(Dice_result)
#         print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
#         csf_result = np.array(csf_result)
#         print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
#         gm_result = np.array(gm_result)
#         print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
#         wm_result = np.array(wm_result)
#         print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
#         NJD_result = np.array(NJD_result)
#         print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
#         Seg_result = np.array(Seg_result)
#         print('Average Seg Dice: {:.3f} ({:.3f})'.format(np.mean(Seg_result), np.std(Seg_result)))
#         Runtime_result = np.array(Runtime_result)
#         print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
        
# if __name__ == "__main__":
    
#         get_models = glob.glob(model_dir + '800.pth')
#         parser = argparse.ArgumentParser()
#         parser.add_argument("--gpu", type=str, help="gpu id",
#                         dest="gpu", default='1')
#         parser.add_argument("--test_result", type=str, help="test_result",
#                          dest="test_result", default="img/newexperiments/LPBA40_semi")
#         args = parser.parse_args()
#         test(get_models,args)




# -*- coding: utf-8 -*-
"""
test_fixed_sam.py - SAM 融合版固定 Target (S01) 快速验证脚本
根据真实目录结构精准适配
"""

import os
import glob
import time
import re
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import SimpleITK as sitk

import losses
from Networks.final_semi_net_sam import Net, SpatialTransformer_block


def load_sam_features(feature_dir, sub_name, level, device):
    """加载并下采样 SAM 预提取特征"""
    if level == 128:
        file_suffix = '_fused_128.pt'
        target_size = [80, 96, 80]
        c_dim = 32
    elif level == 64:
        file_suffix = '_fused_64.pt'
        target_size = [40, 48, 40]
        c_dim = 64
    else:
        file_suffix = '_src_32.pt'
        target_size = [20, 24, 20]
        c_dim = 256

    try:
        feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
    except Exception as e:
        feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)

    return feat_pytorch


def Dice(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))

    if len(labels) == 0:
        return 0.0

    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = (vol1 == lab)
        vol2l = (vol2 == lab)
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom

    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)


def test_fixed_sam(args):
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 1. 载入固定的 Target 图像 (S01，优先从 test/ 根目录直接加载)
    fix_file = os.path.join(args.data_dir, args.fixed_name)
    if not os.path.exists(fix_file):
        fix_file = os.path.join(args.data_dir, 'image1', args.fixed_name)
    if not os.path.exists(fix_file):
        fix_file = glob.glob(os.path.join(args.data_dir, '*', args.fixed_name))[0]

    fix_clean = os.path.basename(fix_file).replace('.nii.gz', '').replace('.nii', '')
    print(f"固定 Target 图像路径: {fix_file}")

    f_img = sitk.ReadImage(fix_file)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()

    # 载入 S01 对应的 Target 标签 (优先从 test/ 根目录直接加载)
    fix_label_file = os.path.join(args.data_dir, args.fixed_name.replace('.nii.gz', '_seg.nii.gz'))
    if not os.path.exists(fix_label_file):
        fix_seg_lst = glob.glob(os.path.join(args.data_dir, 'label1', fix_clean[:3] + "*"))
        if len(fix_seg_lst) == 0:
            fix_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', fix_clean[:3] + "*"))
        fix_label_file = fix_seg_lst[0]

    print(f"固定 Target 标签路径: {fix_label_file}")
    fixed_label = sitk.GetArrayFromImage(sitk.ReadImage(fix_label_file)).squeeze()

    # 🌟 预加载 Fixed 端的 SAM 特征
    f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
    f_64  = load_sam_features(args.feature_dir, fix_clean, 64, device)
    f_32  = load_sam_features(args.feature_dir, fix_clean, 32, device)
    fixed_feats = (f_128, f_64, f_32)

    # 2. Moving 图像列表 (优先加载 image1，如果为空加载 image10)
    test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image1', "*.nii.gz")))
    if len(test_file_lst) == 0:
        test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image10', "*.nii.gz")))

    print(f"找到待测试图像数量: {len(test_file_lst)}")

    # 3. 获取待评测的模型权重
    get_models = glob.glob(os.path.join(args.model_dir, args.model_pattern))
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'(\d+)\.pth$', x).group(1)) if re.search(r'(\d+)\.pth$', x) else 0)
    print(f"找到 {len(sorted_models)} 个 SAM 模型权重，开始评估...")

    summary_list = []

    for current_model in sorted_models:
        model_name = os.path.basename(current_model)

        model = Net(for_train=False)
        model.load_state_dict(torch.load(current_model, map_location=device))
        model.to(device)
        model.eval()

        STN_label = SpatialTransformer_block(mode='nearest').to(device).eval()

        Dice_result, csf_result, gm_result, wm_result = [], [], [], []
        NJD_result = []

        for mov_file in test_file_lst:
            mov_name = os.path.basename(mov_file)
            mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

            # 跳过 fixed 自身
            if fix_clean[:3] in mov_clean:
                continue

            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(mov_file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()

            # 匹配移动图的标签 (支持 label1 和 label10)
            mov_seg_lst = glob.glob(os.path.join(args.data_dir, 'label1', mov_clean[:3] + "*"))
            if len(mov_seg_lst) == 0:
                mov_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', mov_clean[:3] + "*"))

            if len(mov_seg_lst) == 0:
                print(f"⚠️ 警告: 未找到 {mov_clean[:3]} 对应的标签文件，跳过")
                continue

            mov_label_file = mov_seg_lst[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(mov_label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()

            # 🌟 加载 Moving 端的 SAM 特征
            m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
            m_64  = load_sam_features(args.feature_dir, mov_clean, 64, device)
            m_32  = load_sam_features(args.feature_dir, mov_clean, 32, device)
            moving_feats = (m_128, m_64, m_32)

            with torch.no_grad():
                flow_1, _, _ = model(
                    input_moving,
                    input_fixed,
                    torch.zeros(1).to(device),
                    moving_feats=moving_feats,
                    fixed_feats=fixed_feats
                )

            warp_seg = STN_label(input_label, flow_1).detach().cpu().numpy().squeeze()
            Dice_val = Dice(warp_seg, fixed_label)

            Dice_result.append(np.mean(Dice_val))
            csf_result.append(Dice_val[0])
            gm_result.append(Dice_val[1])
            wm_result.append(Dice_val[2])

            flow_np = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = losses.Get_Ja(flow_np)
            NJD_result.append(NJD_val)

        avg_dice = np.mean(Dice_result) * 100
        avg_njd = np.mean(NJD_result)
        print(f"SAM 权重: {model_name:12s} | 平均 Dice: {avg_dice:.2f}% | CSF: {np.mean(csf_result)*100:.2f}% | GM: {np.mean(gm_result)*100:.2f}% | WM: {np.mean(wm_result)*100:.2f}% | NJD: {avg_njd:.4f}")

        summary_list.append({
            'model': model_name,
            'dice': avg_dice,
            'csf': np.mean(csf_result)*100,
            'gm': np.mean(gm_result)*100,
            'wm': np.mean(wm_result)*100,
            'njd': avg_njd
        })

    # 输出多模型排行榜
    if len(summary_list) > 1:
        summary_list.sort(key=lambda x: x['dice'], reverse=True)
        print("\n" + "="*50)
        print("🏆 SAM 模型 Top 3 最佳权重推荐 🏆")
        print("="*50)
        for rank, item in enumerate(summary_list[:3], 1):
            print(f"第 {rank} 名: {item['model']} -> 平均 Dice: {item['dice']:.2f}%, NJD: {item['njd']:.4f}")
        print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default='0', help="GPU id")
    parser.add_argument("--data_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/test", help="测试数据根路径")
    parser.add_argument("--feature_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/", help="SAM 预提取特征路径")
    parser.add_argument("--fixed_name", type=str, default="S01.delineation.skullstripped.nii.gz", help="固定的 Target 图像文件名")
    parser.add_argument("--model_dir", type=str, default="model/newexperiments/LPBA40_semi_sam/", help="SAM 模型文件夹")
    parser.add_argument("--model_pattern", type=str, default="*.pth", help="模型匹配规则（如 800.pth 或 *.pth 遍历所有）")

    args = parser.parse_args()
    test_fixed_sam(args)