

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

# from metrics import mutil_ASSD as assd
# from metrics import metric_SDF as sdf
from write_excel import *
import testNiceNet
import scipy


base_data_dir = '../../data/OASIS1/'
test_data_dir = '../../data/OASIS1/test/'
postname='nii'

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
    test_names = glob.glob(base_data_dir + 'test/image/*.nii.gz')
    test_names = sorted(test_names)
    
    test_seg_names = glob.glob(base_data_dir + 'test/label/*.nii.gz')
    test_seg_names = sorted(test_seg_names)
    atlas = nib.load(test_data_dir + 'OAS1_0457_MR1_mpr_n3_anon_111_t88_masked_gfc.nii.gz')
    atlas_vol = atlas.get_fdata()
    affine = atlas.affine.copy()
    atlas_vol = np.reshape(atlas_vol, (1,) + atlas_vol.shape+(1,))
    
    atlas_seg = nib.load(test_data_dir + 'OAS1_0457_MR1_mpr_n3_anon_111_t88_masked_gfc_fseg.nii.gz')
    atlas_vol_seg = atlas_seg.get_data()
    
    
    
    # atlas_CSF = atlas_vol_seg == 1                              #取出训练图像脑脊液的分割图
    # atlas_CSF = atlas_CSF.astype(np.float32)                #将 bool 转换成 float32
    
    # atlas_GM = atlas_vol_seg == 2
    # atlas_GM = atlas_GM.astype(np.float32)
    
    # atlas_WM = atlas_vol_seg == 3
    # atlas_WM = atlas_WM.astype(np.float32)
    
    atlas_vol_seg = np.reshape(atlas_vol_seg, (1,) + atlas_vol_seg.shape+(1,)) 
    # atlas_CSF = np.reshape(atlas_CSF, (1,) + atlas_CSF.shape+(1,)) 
    # atlas_GM = np.reshape(atlas_GM, (1,) + atlas_GM.shape+(1,)) 
    # atlas_WM = np.reshape(atlas_WM, (1,) + atlas_WM.shape+(1,)) 
        
    # UNET filters
    nf_enc = [16,32,32,32]    #编码器
    nf_dec = [32,32,32,32,32,16,16]
    # model_name = glob.glob('model_result/OASIS1_NICENET-1e-5/*_Regmodel.h5')
    
    # model_name = ['model_result/OASIS1_NICENET-1e-5/{}_Regmodel.h5'.format(i) for i in range(200, 301, 10)]
    model_name = glob.glob('model_result/OASIS1_NICENET-1e-5/270_Regmodel.h5')
    model_name = sorted(model_name)
    model = testNiceNet.NICE_Net_L4(vol_size)
    model.summary()
    for a in range(len(model_name)):
        current_model =model_name[a]
        print(current_model)
        model.load_weights(current_model)

        csf = np.zeros(len(test_seg_names))
        gm = np.zeros(len(test_seg_names))
        wm = np.zeros(len(test_seg_names))
       

        # hcsf = np.zeros(len(test_seg_names))
        # hgm = np.zeros(len(test_seg_names))
        # hwm = np.zeros(len(test_seg_names))

        gg = np.zeros(len(test_seg_names))
      
        for j in range(len(test_names)):
            print(j)
            
            X = nib.load(test_names[j])
            X = X.get_fdata()
            X = np.reshape(X,(1,) + X.shape + (1,))
            X_seg = nib.load(test_seg_names[j])
            X_seg = X_seg.get_fdata()
            mov_down_2 = scipy.ndimage.interpolation.zoom(X, (1,0.5,0.5,0.5,1), order = 1)
            mov_down_4 = scipy.ndimage.interpolation.zoom(X, (1,0.25,0.25,0.25,1), order = 1)
            mov_down_8 = scipy.ndimage.interpolation.zoom(X, (1,0.125,0.125,0.125,1), order = 1)

            X_seg = np.reshape(X_seg,(1,) + X_seg.shape  + (1,))
            moving,flow,warp_seg = model.predict([atlas_vol,X,mov_down_2,mov_down_4,mov_down_8,X_seg])  
            
            '''
            new_seg = nib.Nifti1Image(warp[0,:,:,:,0],affine)
            nib.save(new_seg, '../print/OASIS1_BSDF_1_+NJ_' +str(j) + '_warp.nii')
            
            
            new_flow1 = nib.Nifti1Image(flow[0,:,:,:],affine)
            nib.save(new_flow1, '../print/OASIS1_BSDF_1_+NJ_' +str(j) + '_flow.nii')
            
            new_seg = nib.Nifti1Image(warp_seg[0,:,:,:,0],affine)
            nib.save(new_seg, '../print/OASIS_BSDF_1_+NJ_' +str(j) + '_seg.nii')
            '''

            print(test_names[j])
            
            vals, _ = dice(warp_seg[0,:,:,:,0],atlas_vol_seg[0,:,:,:,0], labels, nargout=2)
            
            
            b = [['nicenet',test_names,np.mean(vals),np.std(vals)                  
                ]]
            write_excel_xls_append('NICE-Net.xlsx',b)
            print('111')
            
            
        #     g = Get_Jac(flow)
        #     # h = assd(warp_seg[0,:,:,:,0],atlas_vol_seg[0,:,:,:,0])
            
        #     # hcsf[j] = h[0][0]
        #     # hgm[j] = h[0][1]
        #     # hwm[j] = h[0][2]
             
        #     csf[j] = vals[0]
        #     gm[j] = vals[1]
        #     wm[j] = vals[2]
            
        #     gg[j] = g
           
            
        # b = [[current_model,np.mean(vals),np.std(vals),np.mean(csf),np.std(csf),np.mean(gm),np.std(gm),np.mean(wm),
        #       np.std(wm),
              
        #     #   np.mean(hcsf),np.mean(hgm),np.mean(hwm),
        #     #         np.std(hcsf),np.std(hgm),np.std(hwm),
                    
        #         np.mean(gg),np.std(gg)]]
        # write_excel_xls_append('excel/OASIS1_nicenet.xlsx',b)
       

    
    
if __name__ == "__main__":        
    test(1)