
#无小形变场版本

# -*- coding: utf-8 -*-
"""
动态LSDF

@author: Dezhuang Kong
"""

import os
import glob
import sys
from argparse import ArgumentParser

# third-party imports
import tensorflow as tf
import numpy as np

# project imports
sys.path.append('ext/medipy-lib')


import Model.NICENET_loss as losses
from tensorboardX import SummaryWriter
import nibabel as nib
import random

from Model import NICENET_networks
import scipy
from tensorflow.keras.layers import concatenate
# import neuron layers, which will be useful for Transforming.
sys.path.append('ext')
sys.path.append('ext/neuron')
sys.path.append('ext/neuron/neuron')
sys.path.append('ext/pynd-lib')
sys.path.append('ext/pytools')
#sys.path.append('../ext/pytools-lib')
import neuron.layers as nrn_layers

logsdir = 'Log/OASIS1_NICENET-1e-5'
if not os.path.isdir(logsdir):
    os.mkdir(logsdir)
writer = SummaryWriter(logsdir)
vol_size = (160,192,160)                
base_data_dir = '../data/OASIS1/'
atlas_dir = '../data/OASIS1/'

train_vol_names =  glob.glob(base_data_dir + 'train/*')


RegWeights = [1.0, 0.0000005,1.0, 
              1/2,0.5*0.0000005,1/2, 
              1/4,0.25*0.0000005,1/4, 
              1/8,0.125*0.0000005,1/8]
           
def train(model,save_name, gpu_id, lr, n_iterations, reg_param, model_save_iter):

    model_dir = 'model_result/OASIS1_NICENET-1e-5/' #模型保存目录
    
    #如果目录不存在，建立文件夹
    if not os.path.isdir(model_dir):
        os.mkdir(model_dir)

    #GPU配置
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            exit(-1)

    opt = tf.keras.optimizers.Adam(lr)
    Regmodel = NICENET_networks.NICE_Net_L4(vol_size)
    Regmodel.summary()
    Regmodel.compile(optimizer=opt,
                    loss=[losses.gradientLoss('l2'),losses.NJ_loss(),losses.cc3D(),
                          losses.gradientLoss('l2'),losses.NJ_loss(),losses.cc3D(),
                          losses.gradientLoss('l2'),losses.NJ_loss(),losses.cc3D(),
                          losses.gradientLoss('l2'),losses.NJ_loss(),losses.cc3D(),
                         ], 
                    loss_weights=RegWeights) 
    # Regmodel.load_weights('new_model_result/OASIS1_NiceNet/300_Regmodel.h5')
    Regmodel.run_eagerly = True
    zero_flow = np.zeros((1, vol_size[0], vol_size[1], vol_size[2], 3))
    for step in range(1,n_iterations+1):
        random.shuffle(train_vol_names)
        for i in range(0,len(train_vol_names)-1,2):
            fixed_index = i
            mov_index = i+1
            fixed_img_path = train_vol_names[fixed_index]
            moving_img_path = train_vol_names[mov_index]
            # print("fix:",fixed_img_path)
            # print("mov:",moving_img_path)
            fixed_img = nib.load(fixed_img_path).get_fdata()
            moving_img = nib.load(moving_img_path).get_fdata()

            atlas_vol = np.reshape(fixed_img, (1,) + fixed_img.shape + (1,))
            X = np.reshape(moving_img, (1,) + moving_img.shape + (1,))
            
            fix_down_2 = scipy.ndimage.interpolation.zoom(atlas_vol, (1,0.5,0.5,0.5,1), order = 1)
            fix_down_4 = scipy.ndimage.interpolation.zoom(atlas_vol, (1,0.25,0.25,0.25,1), order = 1)
            fix_down_8 = scipy.ndimage.interpolation.zoom(atlas_vol, (1,0.125,0.125,0.125,1), order = 1)
            mov_down_2 = scipy.ndimage.interpolation.zoom(X, (1,0.5,0.5,0.5,1), order = 1)
            mov_down_4 = scipy.ndimage.interpolation.zoom(X, (1,0.25,0.25,0.25,1), order = 1)
            mov_down_8 = scipy.ndimage.interpolation.zoom(X, (1,0.125,0.125,0.125,1), order = 1)
            
            Reg_train_loss = Regmodel.train_on_batch([atlas_vol,X,mov_down_2,mov_down_4,mov_down_8], 
                                                     [zero_flow,zero_flow,atlas_vol,
                                                      zero_flow,zero_flow,fix_down_2,
                                                      zero_flow,zero_flow,fix_down_4,
                                                      zero_flow,zero_flow,fix_down_8
                                                        ])
      
           
            train_loss = Reg_train_loss
            
            if not isinstance(train_loss, list):
                train_loss = [train_loss]
    
            printLoss(step, i, train_loss)
            print('Learning Rate = {}'.format(opt._decayed_lr(tf.float32).numpy()))
        # print('111')    
        if(step % model_save_iter == 0):
            Regmodel.save_weights(model_dir + '/' + str(step) + '_Regmodel.h5')
            for  i in range(len(train_loss)):
                writer.add_scalar(str(i), train_loss[i],step)
            
        
    

def printLoss(step, training, train_loss):
    s = str(step) + "," + str(training)

    if(isinstance(train_loss, list) or isinstance(train_loss, np.ndarray)):
        for i in range(len(train_loss)):
            s += "," + str(train_loss[i])
    else:
        s += "," + str(train_loss)
    print(s)
    sys.stdout.flush()


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--model", type=str,dest="model", 
                        choices=['vm1','vm2'],default='vm2',
                        help="Voxelmorph-1 or 2")
    '''parser.add_argument("--save_name", type=str,required=False,
                        dest="save_name", help="Name of model when saving")'''
    parser.add_argument("--save_name", type=str,# required=True,
                        dest="save_name", default='defaultsavedmodel',
                        help="Name of model when saving")
    parser.add_argument("--gpu", type=int,default=1,
                        dest="gpu_id", help="gpu id number")
    parser.add_argument("--lr", type=float, 
                        dest="lr", default=1e-4,help="learning rate") 
    parser.add_argument("--iters", type=int, 
                        dest="n_iterations", default=301,
                        help="number of iterations")
    parser.add_argument("--lambda", type=float, 
                        dest="reg_param", default=1.0,
                        help="regularization parameter")
    parser.add_argument("--checkpoint_iter", type=int,
                        dest="model_save_iter", default=10, 
                        help="frequency of model saves")

    args = parser.parse_args()
    train(**vars(args))
    
#    reduction_ops_common.h:155 : Invalid argument: Invalid reduction dimension (5 for input with 5 dimension(s)
