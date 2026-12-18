# -*- coding: utf-8 -*-
"""
Created on Fri Feb 11 16:36:57 2022

@author: yangyue
"""


from medpy.metric.binary import *
import numpy as np
import matplotlib.pyplot as plt
# import skfmm
import nibabel as nib
import glob
def mutil_seg_HBN(label):
    label = np.reshape(label,(192,224,192))
    BK = np.zeros((192,224,192))
    CSF = np.zeros((192,224,192))
    GM = np.zeros((192,224,192))
    WM = np.zeros((192,224,192))
    CSF1 = np.zeros((192,224,192))
    GM1 = np.zeros((192,224,192))
    WM1 = np.zeros((192,224,192))
    BK[label ==0] =1
    CSF[label==1] =1
    GM[label ==2] =1
    WM[label ==3] =1
    return BK,CSF,GM,WM

def mutil_ASSD_Liver(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = Livermutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = Livermutil_seg(y_pred)
    a2 = assd(T_CSF,P_CSF)
    # a3 = assd(T_GM,P_GM)
    # a4 = assd(T_WM,P_WM)
    mean = a2
    hd1 = [[a2, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1


def mutil_hd95_Liver(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = Livermutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = Livermutil_seg(y_pred)
    a2 = hd95(T_CSF,P_CSF)
    # a3 = hd95(T_GM,P_GM)
    # a4 = hd95(T_WM,P_WM)
    mean = a2
    hd1 = [[a2, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_ASSD_Liver(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = Livermutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = Livermutil_seg(y_pred)
    a2 = assd(T_CSF,P_CSF)
    # a3 = assd(T_GM,P_GM)
    # a4 = assd(T_WM,P_WM)
    mean = a2
    hd1 = [[a2, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1


def mutil_hd95_Liver(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = Livermutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = Livermutil_seg(y_pred)
    a2 = hd95(T_CSF,P_CSF)
    # a3 = hd95(T_GM,P_GM)
    # a4 = hd95(T_WM,P_WM)
    mean = a2
    hd1 = [[a2, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1   
    
def mutil_seg_224(label):
    label = np.reshape(label,(192,224,192))
    BK = np.zeros((192,224,192))
    CSF = np.zeros((192,224,192))
    GM = np.zeros((192,224,192))
    WM = np.zeros((192,224,192))
    CSF1 = np.zeros((192,224,192))
    GM1 = np.zeros((192,224,192))
    WM1 = np.zeros((192,224,192))
    BK[label ==0] =1
    CSF[label==1] =1
    GM[label ==2] =1
    WM[label ==3] =1
    
    
    CSF1[label==4] =1
    GM1[label ==5] =1
    WM1[label ==6] =1

    return CSF,GM,WM,CSF1,GM1,WM1

def mutil_hd_6(y_true, y_pred):
    T_CSF,T_GM,T_WM,T_CSF1,T_GM1,T_WM1 = mutil_seg_224(y_true)
    P_CSF,P_GM,P_WM,P_CSF1,P_GM1,P_WM1 = mutil_seg_224(y_pred)
    a2 = hd(T_CSF,P_CSF)
    a3 = hd(T_GM,P_GM)
    a4 = hd(T_WM,P_WM)
    
    a5 = hd(T_CSF1,P_CSF1)
    a6 = hd(T_GM1,P_GM1)
    a7 = hd(T_WM1,P_WM1)
    
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4,a5,a6,a7, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_seg(label):
    label = np.reshape(label,(160,192,160))
    BK = np.zeros((160,192,160))
    CSF = np.zeros((160,192,160))
    GM = np.zeros((160,192,160))
    WM = np.zeros((160,192,160))
    BK[label ==0] =1
    CSF[label==1] =1
    GM[label ==2] =1
    WM[label ==3] =1
    return BK,CSF,GM,WM

def Livermutil_seg(label):
    label = np.reshape(label,(128,128,128))
    BK = np.zeros((128,128,128))
    CSF = np.zeros((128,128,128))
    GM = np.zeros((128,128,128))
    WM = np.zeros((128,128,128))
    BK[label ==0] =1
    CSF[label==1] =1
    GM[label ==2] =1
    WM[label ==3] =1
    return BK,CSF,GM,WM

def mutil_hd(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = mutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = mutil_seg(y_pred)
    a2 = hd(T_CSF,P_CSF)
    a3 = hd(T_GM,P_GM)
    a4 = hd(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_hd95(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = mutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = mutil_seg(y_pred)
    a2 = hd95(T_CSF,P_CSF)
    a3 = hd95(T_GM,P_GM)
    a4 = hd95(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_hd95_HBN(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = mutil_seg_HBN(y_true)
    P_BK,P_CSF,P_GM,P_WM = mutil_seg_HBN(y_pred)
    a2 = hd95(T_CSF,P_CSF)
    a3 = hd95(T_GM,P_GM)
    a4 = hd95(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_ASSD_HBN(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = mutil_seg_HBN(y_true)
    P_BK,P_CSF,P_GM,P_WM = mutil_seg_HBN(y_pred)
    a2 = assd(T_CSF,P_CSF)
    a3 = assd(T_GM,P_GM)
    a4 = assd(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def mutil_ASSD(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = mutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = mutil_seg(y_pred)
    a2 = assd(T_CSF,P_CSF)
    a3 = assd(T_GM,P_GM)
    a4 = assd(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def Livermutil_hd(y_true, y_pred):
    T_BK,T_CSF,T_GM,T_WM = Livermutil_seg(y_true)
    P_BK,P_CSF,P_GM,P_WM = Livermutil_seg(y_pred)
    a2 = hd(T_CSF,P_CSF)
    a3 = hd(T_GM,P_GM)
    a4 = hd(T_WM,P_WM)
    mean = (a2+a3+a4)/3
    hd1 = [[a2,a3,a4, mean], ]
#    BK = accuracy(T_BK,P_BK)
    return hd1

def SDF(data):
    
    Background = data == 0
    CSF = data == 1
    GM = data == 2
    WM = data == 3
   
    Background = Background.astype(np.float32)
    CSF = CSF.astype(np.float32)
    GM = GM.astype(np.float32)
    WM = WM.astype(np.float32)

   
    CSF = np.where(CSF, 0, -1) + 0.5
    WM= np.where(WM, 0, -1) + 0.5
    GM = np.where(GM, 0, -1) + 0.5
    
    
    CSF_D = skfmm.distance(CSF, dx=1)
    CSF_D[CSF_D>5] = 5
    CSF_D[CSF_D<-5] = -5

    
    GM_D = skfmm.distance(GM, dx=1)
    GM_D[GM_D>5] = 5
    GM_D[GM_D<-5] = -5

    
    WM_D = skfmm.distance(WM, dx=1)
    WM_D[WM_D>5] = 5
    WM_D[WM_D<-5] = -5
    

    
    return CSF_D,GM_D,WM_D

def metric_SDF(y_true,y_pred):
    T_CSF,T_GM,T_WM = SDF(y_true)
    P_CSF,P_GM,P_WM = SDF(y_pred)
    
    a = np.mean(np.abs(T_CSF-P_CSF))
    b = np.mean(np.abs(T_GM-P_GM))
    c = np.mean(np.abs(T_WM-P_WM))
    
    d = (a + b + c)/3
    
    return d



