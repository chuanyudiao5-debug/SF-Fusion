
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
# from Networks import final_uns_net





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

# model_dir = 'model/newexperiments/LPBA40_uns/'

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
#         model = final_uns_net.Net(for_train=False)
#         model.load_state_dict(torch.load(current_model,map_location='cuda:1'))
#         model.to(device)
#         model.eval()
        
#         # transfer model
#         STN_img = final_uns_net.SpatialTransformer_block(mode='bilinear')  
#         STN_img.to(device)
#         STN_img.eval()
        
#         STN_label = final_uns_net.SpatialTransformer_block(mode='nearest')  
#         STN_label.to(device)
#         STN_label.eval()
        
#         Dice_result = [] 
#         csf_result = []
#         gm_result = []
#         wm_result = []
#         NJD_result = []
#         Runtime_result = []
        
#         for file in test_file_lst:
#             name = os.path.split(file)[1]
#             input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
#             input_moving = torch.from_numpy(input_moving).to(device).float()
            
#             label_file = glob.glob(os.path.join('../data/LPBA/test/label1', name[:3] + "*"))[0]
#             input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
#             input_label = torch.from_numpy(input_label).to(device).float()   
            
#             total_params = sum(p.numel() for p in model.parameters())
#             print(f"total parameters: {total_params}")
            
            
#             t = time.time()
#             with torch.no_grad():
#                 flow_1 = model(input_moving,input_fixed)
#             Runtime_val = time.time() - t
            
#             # Msegdec_output = mseg_feat[-1]
#             # Fsegdec_output = fseg_feat[-1]
            
#             warped = STN_img(input_moving,flow_1)
#             warp_seg = STN_label(input_label, flow_1)
#             warp_seg11 = warp_seg
#             warp_seg = warp_seg.detach().cpu().numpy().squeeze()
#             fix_seg = fixed_label.detach().cpu().numpy().squeeze()
            
#             Dice_val = Dice(warp_seg, fix_seg)
#             Dice_result.append(Dice_val)
#             csf_result.append(Dice_val[0])
#             gm_result.append(Dice_val[1])
#             wm_result.append(Dice_val[2])
            
            
#             flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#             NJD_val = losses.Get_Ja(flow)
#             NJD_result.append(NJD_val)  
#             Runtime_result.append(Runtime_val)
            
#             print('name:',name)
#             print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
#             print('NJD: {:.3f}'.format(NJD_val))
#             print('Runtime: {:.3f}'.format(Runtime_val))
         
#             b = [[current_model,name,np.mean(Dice_result),np.std(Dice_result)                  
#                 ]]
#             write_excel_xls_append('excel/Pvalue/DAFF-Net-uns.xlsx',b)
        
#             # if '07' in file:  
#             #     save_image(warp_seg11, f_img, "LPBA40_ouruns_warpedseg.nii.gz")    
#             #     save_image(flow_1.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_ouruns_flow.nii.gz")
#             #     save_image(warped, f_img, "LPBA40_ouruns_warped.nii.gz")
#             #     save_image(Msegdec_output.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_Msegdec_output.nii.gz")       
#             #     save_image(Fsegdec_output.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_Fsegdec_output.nii.gz")                    
#             # del flow_1
            
#         # b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
#         #         np.mean(NJD_result),np.std(NJD_result)]]
#         # write_excel_xls_append('excel/newexperiments/LPBA40_uns_1.xlsx',b)
        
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
#         Runtime_result = np.array(Runtime_result)
#         print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
        
# if __name__ == "__main__":
    
#         get_models = glob.glob(model_dir + '760.pth')
#         parser = argparse.ArgumentParser()
#         parser.add_argument("--gpu", type=str, help="gpu id",
#                         dest="gpu", default='1')
#         parser.add_argument("--test_result", type=str, help="test_result",
#                          dest="test_result", default="img/newexperiments/LPBA40_uns")
#         args = parser.parse_args()
#         test(get_models,args)

# python imports
import os
import glob
import time
import re
import argparse

# external imports
import torch
import numpy as np
import SimpleITK as sitk
import torch.utils.data as Data

# internal imports
from write_excel import *
import losses
from Networks import final_uns_net
from generators import Dataset

def compute_label_dice(gt, pred):
    cls_lst = [1,2,3]   # 1 脑积液  2脑灰质    3脑白质   
    dice_lst = []
    for cls in cls_lst:
        dice = losses.DSC(gt == cls, pred == cls)
        dice_lst.append(dice)
    return dice_lst

def Dice(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))
    if len(labels)==0:
        return 0.0
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom
    return dicem if nargout == 1 else (dicem, labels)

def NJD(flow):
    D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
    D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
    D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
    D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
    Ja_value = D1-D2+D3
    return np.sum(Ja_value<0)

def make_dirs():
    if not os.path.exists(args.test_result):
        os.makedirs(args.test_result)

def save_image(img, ref_img, name):
    img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
    img.SetOrigin(ref_img.GetOrigin())
    img.SetDirection(ref_img.GetDirection())
    img.SetSpacing(ref_img.GetSpacing())
    sitk.WriteImage(img, os.path.join(args.test_result, name))

model_dir = '/model/newexperiments/LPBA40_uns_/'

def test(model_name, args):
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 1. --- 准备测试数据加载器 (Moving 图像: S02-S10) ---
    test_file_lst = glob.glob(os.path.join('../data/LPBA/test/image1', "*.nii.gz"))
    DS = Dataset(files=test_file_lst) 
    DL = Data.DataLoader(DS, batch_size=1, shuffle=False)
    print(f"The number of test data: {len(test_file_lst)}")

    # 2. --- [硬核修复] 直接加载 S01 (Fixed) ---
    # 根据你之前的代码，S01 应该在 image1 的上一层
    s01_path = "../data/LPBA/test/S01.delineation.skullstripped.nii.gz"
    
    # 检查一下文件到底在不在，不在直接报错提醒路径
    if not os.path.exists(s01_path):
        print(f"❌ 还是找不到 S01！请检查这个路径对不对: {os.path.abspath(s01_path)}")
        return 

    # 利用 Dataset 类单独加载 S01 及其 MedSAM2 特征
    fixed_DS = Dataset(files=[s01_path])
    f_gray, f_feat_list, _ = fixed_DS[0]
    
    # 准备 input_fixed (1, 1, D, H, W)
    input_fixed = torch.from_numpy(f_gray).unsqueeze(0).to(device).float()
    # 准备 feat_f (列表，每个元素增加 batch 维)
    feat_f = [f.unsqueeze(0).to(device).float() for f in f_feat_list]

    # 加载 S01 的标签 (用于计算 Dice)
    f_seg_path = "../data/LPBA/test/S01.delineation.skullstripped_seg.nii.gz"
    f_seg = sitk.ReadImage(f_seg_path)
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()
    
    # 3. --- 模型加载与推理 ---
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    for a in range(0, model_num):
        current_model = sorted_models[a]
        print(f'\nTesting Model: {current_model}')
        
        # 实例化 Net
        model = final_uns_net.Net(for_train=False)
        # model = final_uns_net.Nets(for_train=False)
        model.load_state_dict(torch.load(current_model, map_location=device))
        model.to(device)
        model.eval()
        
        STN_img = final_uns_net.SpatialTransformer_block(mode='bilinear').to(device).eval()
        STN_label = final_uns_net.SpatialTransformer_block(mode='nearest').to(device).eval()
        
        Dice_result, csf_result, gm_result, wm_result, NJD_result, Runtime_result = [], [], [], [], [], []
        
        for data in DL:
            gray, feat_list, name = data
            name = os.path.split(name[0])[1] # 只要文件名，不要长路径
            
            # 如果列表里混进了 S01，跳过
            if "S01" in name:
                continue
            
            input_moving = gray.to(device).float()
            feat_m = [f.to(device).float() for f in feat_list]

            # 找到对应的 Moving Label
            label_file = glob.glob(os.path.join('../data/LPBA/test/label1', name[:3] + "*"))[0]
            input_label = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]).to(device).float() 
            
            t = time.time()
            with torch.no_grad():
                # 4. --- 传入 4 个参数 ---
                flow_1 = model(input_moving, input_fixed, feat_m, feat_f)
            Runtime_val = time.time() - t
            
            # 计算变形结果
            warp_seg = STN_label(input_label, flow_1)
            warp_seg_np = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()
            
            # 计算 Dice
            Dice_val = Dice(warp_seg_np, fix_seg_np)
            Dice_result.append(Dice_val)
            csf_result.append(Dice_val[0]); gm_result.append(Dice_val[1]); wm_result.append(Dice_val[2])
            
            # 计算 NJD
            flow_np = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = losses.Get_Ja(flow_np)
            NJD_result.append(NJD_val)
            Runtime_result.append(Runtime_val)
            
            print(f'Sample: {name} | Dice: {np.mean(Dice_val):.6f} | NJD: {NJD_val:.6f}')
            
            # 写入 Excel
            b = [[current_model, name, np.mean(Dice_val), NJD_val]]
            write_excel_xls_append('excel/Pvalue/DAFF-Net-uns.xlsx', b)
        
        print(f'\nFinal Average Dice: {np.mean(Dice_result):.6f}')

if __name__ == "__main__":
    get_models = glob.glob(model_dir + '780.pth')
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, dest="gpu", default='1')
    parser.add_argument("--test_result", type=str, dest="test_result", default="img/newexperiments/LPBA40_uns_Trans")
    args = parser.parse_args()
    test(get_models, args)