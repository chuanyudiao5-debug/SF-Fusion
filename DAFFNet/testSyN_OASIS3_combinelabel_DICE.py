#!/usr/bin/env python
"""
This example illustrates how to use the classic Demons registration algorithm.
The user supplied parameters for the algorithm are the number of iterations and the standard deviations for the Gaussian smoothing of the total displacement field.
Additional methods which control regularization, total field smoothing for elastic model or update field smoothing for viscous model are available.

The underlying assumption of the demons framework is that the intensities of homologous points are equal.
The example uses histogram matching to make the two images similar prior to registration.
This is relevant for registration of MR images where the assumption is not valid.
For other imaging modalities where the assumption is valid, such as CT, this step is not necessary.
Additionally, the command design pattern is used to monitor registration progress.
The resulting deformation field is written to file.
"""
from __future__ import print_function

import SimpleITK as sitk
import sys
sys.path.append('ext/medipy-lib')
import os
import numpy as np
import glob
from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
from dipy.align.imwarp import DiffeomorphicMap
from dipy.align.metrics import CCMetric
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.image import load_nifti, save_nifti
from dipy.io.gradients import read_bvals_bvecs
import os.path
import nibabel as nib
# from dipy.viz import regtools


from write_excel import *

def Dice(vol1, vol2, labels=None, nargout=1):
    
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # remove background

    if len(labels)==0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
        dicem[idx] = top / bottom

    if nargout == 1:
        # return np.mean(dicem)
        return dicem
    else:
        return (dicem, labels)


def SyN(moving_filename,moving_mask_filename,fixed_filename):
    metric = CCMetric(3)
    static, static_affine = load_nifti(fixed_filename)
    ##moving
    moving, moving_affine = load_nifti(moving_filename)
    moving_mask,moving_mask_affine = load_nifti(moving_mask_filename)
    level_iters = [10, 10, 5]
    sdr = SymmetricDiffeomorphicRegistration(metric, level_iters)
    mapping = sdr.optimize(static, moving, static_affine, moving_affine)
    warped_moving = mapping.transform(moving)
    flow = mapping.backward
    warped_moving_mask = mapping.transform(moving_mask,'nearest')
    return flow,warped_moving,warped_moving_mask,static_affine


def Registration(DatasetName):
    
   
    
    test_file_lst = glob.glob(os.path.join('../data/OASIS3/test50/newimage50', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))
    
    Dice_result = [] 
   
    for file_i in test_file_lst:
        fix_name = file_i
        fix_name_1 = os.path.split(file_i)[1]
        fix_seg_lst  = glob.glob(os.path.join('../data/OASIS3/test50/combinelabel50', fix_name_1[:17] + "*"))[0]
        fix_seg = nib.load(fix_seg_lst)
        fix_seg = fix_seg.get_fdata()
        fix_seg = np.reshape(fix_seg, (1,) + fix_seg.shape+(1,)) 
        
        for file_j in test_file_lst:
            if file_i != file_j:
                mov_name = file_j
                mov_name_1 = os.path.split(file_j)[1]
               
                mov_seg_lst = glob.glob(os.path.join('../data/OASIS3/test50/combinelabel50', mov_name_1[:17] + "*"))[0]
        
                flow_image,warped_image,warped_seg,affine= SyN(mov_name,mov_seg_lst,fix_name)
    
                # flow_image = np.reshape(flow_image, (1,) + flow_image.shape) 
                # warped_image = np.reshape(warped_image, (1,) + warped_image.shape+(1,)) 
                warped_seg = np.reshape(warped_seg, (1,) + warped_seg.shape+(1,)) 

                # nib.save(nib.Nifti1Image(flow_image[0,:,:,:,:],affine),predict_flow_dir+DataName.replace('.nii.gz','_flow.nii.gz'))
                # nib.save(nib.Nifti1Image(warped_image[0,:,:,:,0],affine),predict_wrap_dir+DataName.replace('.nii.gz','_warped.nii.gz'))
                # nib.save(nib.Nifti1Image(warped_seg[0,:,:,:,0],affine),predict_wrap_seg_dir+DataName.replace('.nii.gz','__warpedseg.nii.gz'))
                Dice_val = Dice(warped_seg[0,:,:,:,0],fix_seg[0,:,:,:,0])
                Dice_result.append(Dice_val)
             
                print('fix:',fix_name_1,'mov:',mov_name_1)
                
        b = [[DatasetName],np.mean(Dice_result,axis=0)]           
        write_excel_xls_append('excel/newexperiments/combinelabel/SyN.xlsx',b)
                

      
   


if __name__ == '__main__':
    Registration('OASIS3')






