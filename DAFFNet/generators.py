import os
import glob
import sys
import numpy as np
import SimpleITK as sitk
import torch.utils.data as Data
import random
import torch


'''
通过继承Data.Dataset，实现将一组Tensor数据对封装成Tensor数据集
至少要重载__init__，__len__和__getitem__方法
'''


class DatasetOASIS1_35label(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
      
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
        Start = self.files[index].rfind('/O')
        trainsegDir = '../data/OASIS1_35label/4label' + self.files[index][Start:-12]
        img_seg = sitk.GetArrayFromImage(sitk.ReadImage(trainsegDir + '_fseg.nii.gz'))[np.newaxis, ...]
        # 返回值自动转换为torch的tensor类型
        return img_arr,img_seg,self.files[index]




class newDatasetlearn2reg(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
    
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]  
        img_arr = (img_arr - np.min(img_arr)) / (np.max(img_arr)-np.min(img_arr))
        img_arr = img_arr[:,16:176,16:208,:]
        return img_arr,self.files[index]


class Datasetlearn2reg(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
    
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]  
        img_arr = (img_arr - np.min(img_arr)) / (np.max(img_arr)-np.min(img_arr))
        
        return img_arr,self.files[index]



class DatasetLPBA_seg(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
        Start = self.files[index].rfind('/S')
        trainsegDir = '../data/LPBA/train_seg' + self.files[index][Start:-7]
        img_seg = sitk.GetArrayFromImage(sitk.ReadImage(trainsegDir + '_seg.nii.gz'))[np.newaxis, ...]
        # 返回值自动转换为torch的tensor类型
        return img_arr,img_seg,self.files[index]


class DatasetOASIS3_seg(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
        Start = self.files[index].rfind('/O')
        trainsegDir = '../data/OASIS3/train_seg' + self.files[index][Start:-7]
        img_seg = sitk.GetArrayFromImage(sitk.ReadImage(trainsegDir + '.nii.gz'))[np.newaxis, ...]
        # 返回值自动转换为torch的tensor类型
        return img_arr,img_seg,self.files[index]


# class DatasetOASIS1_seg(Data.Dataset):
#     def __init__(self, files):
#         # 初始化
#         self.files = files

#     def __len__(self):
#         # 返回数据集的大小
#         return len(self.files)

#     def __getitem__(self, index):
#         # 索引数据集中的某个数据，还可以对数据进行预处理
#         # 下标index参数是必须有的，名字任意
#         img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
#         Start = self.files[index].rfind('/O')
#         trainsegDir = '../data/OASIS1/train_seg' + self.files[index][Start:-7]
#         img_seg = sitk.GetArrayFromImage(sitk.ReadImage(trainsegDir + '_fseg.nii.gz'))[np.newaxis, ...]
#         # 返回值自动转换为torch的tensor类型
#         return img_arr,img_seg,self.files[index]
class DatasetOASIS1_seg(Data.Dataset):

  def __init__(self, files):
    self.files = files

  def __len__(self):
    return len(self.files)

  def __getitem__(self, index):
    img_path = self.files[index]
    # 读取原始图像 (1, 160, 192, 160)
    img_arr = sitk.GetArrayFromImage(sitk.ReadImage(img_path))[np.newaxis, ...]

    # 1. 把路径中的 /train/ 替换成 /train_seg/
    # 2. 把文件名后缀 .nii.gz 替换成 _fseg.nii.gz
    seg_path = img_path.replace('/train/', '/train_seg/').replace(
        '.nii.gz', '_fseg.nii.gz'
    )

    if not os.path.exists(seg_path):
      raise FileNotFoundError(
          f'找不到对应的分割文件: {seg_path}\n原图路径: {img_path}'
      )

    img_seg = sitk.GetArrayFromImage(sitk.ReadImage(seg_path))[np.newaxis, ...]

    return img_arr, img_seg, img_path

# class Dataset(Data.Dataset):
#     def __init__(self, files):
#         # 初始化
#         self.files = files

#     def __len__(self):
#         # 返回数据集的大小
#         return len(self.files)

#     def __getitem__(self, index):
#         # 索引数据集中的某个数据，还可以对数据进行预处理
#         # 下标index参数是必须有的，名字任意
#         img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
#         return img_arr,self.files[index]


class Dataset(Data.Dataset):
    def __init__(self, files, feat_dir="/home/chaosuan/dcy/VoxelMorphSAM/LPBA/LPBAfeature"):
        # 初始化
        self.files = files
        self.feat_dir = feat_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        # 1. 读取原始图像 (.nii.gz)
        img_path = self.files[index]
        img_sitk = sitk.ReadImage(img_path)
        img_arr = sitk.GetArrayFromImage(img_sitk)[np.newaxis, ...] # 维度: (1, 160, 192, 160)
        
        # 2. 提取文件名核心前缀
        # 例如: /path/S01.delineation.skullstripped.nii.gz -> S01.delineation.skullstripped
        file_name = os.path.split(img_path)[1].replace('.nii.gz', '')

        # 3. 按照你提供的后缀加载 MedSAM2 特征 (.pt 文件)
        # 使用 map_location='cpu' 是为了防止多进程加载时把显存瞬间占满
        try:
            # 32尺度 (注意：你提供的是 _src_32.pt)
            f32 = torch.load(os.path.join(self.feat_dir, f"{file_name}_src_32.pt"), map_location='cpu')
            # 64尺度 (注意：你提供的是 _fused_64.pt)
            f64 = torch.load(os.path.join(self.feat_dir, f"{file_name}_fused_64.pt"), map_location='cpu')
            # 128尺度 (注意：你提供的是 _fused_128.pt)
            f128 = torch.load(os.path.join(self.feat_dir, f"{file_name}_fused_128.pt"), map_location='cpu')
        except FileNotFoundError as e:
            print(f"错误：找不到特征文件！前缀是: {file_name}")
            raise e

        # 4. 返回图像、特征列表、以及路径
        return img_arr, [f32, f64, f128], img_path

    
    
