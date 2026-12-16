

import sys
import glob
import gc
#import apps as app
# third party
import tensorflow as tf
import numpy as np
#import dataprint
# project

sys.path.append('ext/medipy-lib')

#import networks
from medipy.metrics import dice,Get_Jac
import os

import nibabel as nib

from metrics import mutil_ASSD as assd
# from metrics import metric_SDF as sdf
from write_excel import *
import testNiceNet
import scipy


labels = np.array([1,2,3])

def test( gpu_id, vol_size=(160,192,160)):
    
    #GPU配置
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            exit(-1)
    #测试图像列表
    
    test_file_lst = glob.glob(os.path.join('../../data/OASIS1/test/image50', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))
    

    model_name = glob.glob('model_result/OASIS1_NICENET-1e-5/270_Regmodel.h5')
    model_name = sorted(model_name)
    model = testNiceNet.NICE_Net_L4(vol_size)
    model.summary()
    model.load_weights(model_name[0])
    print('current model and i: ', model_name)
    
    Dice_result = [] 
    csf_result = []
    gm_result = []
    wm_result = []
    NJD_result = []
    
    hcsf = []
    hgm = []
    hwm = []
    
    for file_i in test_file_lst:
        fix_img = nib.load(file_i)
        fix_img = fix_img.get_fdata()
        fix_img = np.reshape(fix_img, (1,) + fix_img.shape+(1,))
        fix_name = os.path.split(file_i)[1]
        
        fix_seg_lst  = glob.glob(os.path.join('../../data/OASIS1/test/label50', fix_name[:9] + "*"))[0]
        fix_seg = nib.load(fix_seg_lst)
        fix_seg = fix_seg.get_fdata()
        fix_seg = np.reshape(fix_seg, (1,) + fix_seg.shape+(1,)) 
        
        for file_j in test_file_lst:
            if file_i != file_j:
                mov_img = nib.load(file_j)
                mov_img = mov_img.get_fdata()
                mov_img = np.reshape(mov_img, (1,) + mov_img.shape+(1,))
                mov_name = os.path.split(file_j)[1]
               
                mov_seg_lst = glob.glob(os.path.join('../../data/OASIS1/test/label50', mov_name[:9] + "*"))[0]
                mov_seg = nib.load(mov_seg_lst)
                mov_seg = mov_seg.get_fdata()
                mov_seg = np.reshape(mov_seg, (1,) + mov_seg.shape+(1,)) 
                
                mov_down_2 = scipy.ndimage.interpolation.zoom(mov_img, (1,0.5,0.5,0.5,1), order = 1)
                mov_down_4 = scipy.ndimage.interpolation.zoom(mov_img, (1,0.25,0.25,0.25,1), order = 1)
                mov_down_8 = scipy.ndimage.interpolation.zoom(mov_img, (1,0.125,0.125,0.125,1), order = 1)    

                moving,flow,warp_seg = model.predict([fix_img,mov_img,mov_down_2,mov_down_4,mov_down_8,mov_seg])  
            
                Dice_val, _ = dice(warp_seg[0,:,:,:,0],fix_seg[0,:,:,:,0], labels, nargout=2)
                Dice_result.append(Dice_val)
                csf_result.append(Dice_val[0])
                gm_result.append(Dice_val[1])
                wm_result.append(Dice_val[2])
                
                NJD_val = Get_Jac(flow)
                NJD_result.append(NJD_val)
                
                h = assd(warp_seg[0,:,:,:,0],fix_seg[0,:,:,:,0])
                hcsf.append(h[0][0])
                hgm.append(h[0][1])
                hwm.append(h[0][2])

                print('fix:',fix_name,'mov:',mov_name)
    b = [[model_name,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
                np.mean(NJD_result),np.std(NJD_result),np.mean(hcsf),np.std(hcsf),np.mean(hgm),np.std(hgm),np.mean(hwm),np.std(hwm)]]            
        
    write_excel_xls_append('excel/Dice-Assd-Njd.xlsx',b)
                

      
       

    
    
if __name__ == "__main__":        
    test(0)