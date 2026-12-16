import os
import glob
import sys
import numpy as np
import SimpleITK as sitk
import torch.utils.data as Data
import torch


'''
通过继承Data.Dataset，实现将一组Tensor数据对封装成Tensor数据集
至少要重载__init__，__len__和__getitem__方法
'''

class Dataset(Data.Dataset):
    def __init__(self, filesmov,filesfix):
        # 初始化
        self.files_mov = filesmov
        self.files_fix = filesfix

    def __len__(self):
        # 返回数据集的大小
        return len(self.files_mov)

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意
        mov_img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files_mov[index]))[np.newaxis, ...]   # (1, 160, 192, 160)
        fix_img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files_fix[index]))[np.newaxis, ...]
        
        
        # 返回值自动转换为torch的tensor类型
        return fix_img_arr,mov_img_arr,self.files_fix[index],self.files_mov[index]
    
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



    
class Dataset1(Data.Dataset):
    def __init__(self, files):
        # 初始化
        self.files = files

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.files[index]))[np.newaxis, ...]
        
        # 返回值自动转换为torch的tensor类型
        return img_arr,self.files[index]


class Dataset_test_OASIS1(Data.Dataset):
    def __init__(self, files,segfiles,attributes):
        # 初始化
        self.files = files
        self.attributes = attributes
        self.segfiles = segfiles

    def __len__(self):
        # 返回数据集的大小
        return len(self.files)

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意
        pheno = ((self.attributes[self.files[index]].astype('float32'))/96) [np.newaxis, ...]
        img_arr = (sitk.GetArrayFromImage(sitk.ReadImage(self.files[index])).astype('float32'))[np.newaxis, ...]
        seg_arr = sitk.GetArrayFromImage(sitk.ReadImage(self.segfiles[index]))
        seg_arr = self.mask_to_one_hot(torch.from_numpy(seg_arr).unsqueeze(0), 4)
        

        ids = index
        # 返回值自动转换为torch的tensor类型
        return pheno , img_arr , seg_arr ,ids
    def mask_to_one_hot(self, mask, n_classes):
        """
        Convert a segmentation mask to one-hot coded tensor
        :param mask: mask tensor of size 1xDxMxN
        :param n_classes: number of classes
        :return: one_hot: CxDxMxN
        """
        one_hot_shape = list(mask.shape)
        one_hot_shape[0] = n_classes

        mask_one_hot = torch.zeros(one_hot_shape)

        mask_one_hot.scatter_(0, mask.long(), 1)

        return mask_one_hot


    

    

    
    
