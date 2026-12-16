import sys



import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv3D,Activation,Input,UpSampling3D,Add,Dropout,BatchNormalization,MaxPooling3D,concatenate,add,Multiply, multiply
from tensorflow.keras.layers import LeakyReLU, Reshape,Lambda
from tensorflow.keras.layers import Subtract
from tensorflow.keras.initializers import RandomNormal
import tensorflow.keras.initializers
import tensorflow.keras.layers as KL
# import neuron layers, which will be useful for Transforming.
sys.path.append('./ext/')
import neuron.layers as nrn_layers



# Registration step L=5
def NICE_Net_L5(vol_size, channels=1):
    
    # inputs
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    Down_size = [int(i*1/2) for i in vol_size]
    mov_down_2 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/4) for i in vol_size]
    mov_down_4 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/8) for i in vol_size]
    mov_down_8 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/16) for i in vol_size]
    mov_down_16 = Input(shape=[*Down_size, channels])
    
    # Encoder
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # Decoder 
    # registration step 1
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_5)
    x = LeakyReLU(0.2)(x)
    flow_5 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_5')(x)
    
    # registration step 2
    flow_5_up = trf_resize(flow_5, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_8, flow_5_up])
    x = concatenate([warped_mov, flow_5_up])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_5)
    x = concatenate([x_fix_4, x, x_mov])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_4)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)   
    flow_4 = add([x, flow_5_up], name='flow_4')
    
    # registration step 3
    flow_4_up = trf_resize(flow_4, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_4, flow_4_up])
    x = concatenate([warped_mov, flow_4_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_4)
    x = concatenate([x_fix_3, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_3)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_3 = add([x, flow_4_up], name='flow_3')
    
    # registration step 4
    flow_3_up = trf_resize(flow_3, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_2, flow_3_up])
    x = concatenate([warped_mov, flow_3_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_3)
    x = concatenate([x_fix_2, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_2 = add([x, flow_3_up], name='flow_2')
    
    # registration step 5
    flow_2_up = trf_resize(flow_2, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
    x = concatenate([warped_mov, flow_2_up])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x, x_mov])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_1 = add([x, flow_2_up], name='flow_1')
    
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
    warped_moving_3 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_3', indexing='ij')([mov_down_4, flow_3])
    warped_moving_4 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_4', indexing='ij')([mov_down_8, flow_4])
    warped_moving_5 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_5', indexing='ij')([mov_down_16, flow_5])
    
    return Model(inputs=[fixed, moving, mov_down_2, mov_down_4, mov_down_8, mov_down_16], outputs=[flow_1, warped_moving_1, flow_2, warped_moving_2, flow_3, warped_moving_3, flow_4, warped_moving_4, flow_5, warped_moving_5])


# Registration step L=4
def NICE_Net_L4(vol_size, channels=1):

    # inputs
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    Down_size = [int(i*1/2) for i in vol_size]
    mov_down_2 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/4) for i in vol_size]
    mov_down_4 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/8) for i in vol_size]
    mov_down_8 = Input(shape=[*Down_size, channels])
    
    # Encoder
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # Decoder
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    # registration step 1
    x = UpSampling3D()(x_5)
    x = concatenate([x_fix_4, x, x_mov_4])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_4)
    x = LeakyReLU(0.2)(x)
    flow_4 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_4')(x)   
    
    # registration step 2
    flow_4_up = trf_resize(flow_4, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_4, flow_4_up])
    x = concatenate([warped_mov, flow_4_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_4)
    x = concatenate([x_fix_3, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_3)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_3 = add([x, flow_4_up], name='flow_3')
    
    # registration step 3
    flow_3_up = trf_resize(flow_3, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_2, flow_3_up])
    x = concatenate([warped_mov, flow_3_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_3)
    x = concatenate([x_fix_2, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_2 = add([x, flow_3_up], name='flow_2')
    
    # registration step 4
    flow_2_up = trf_resize(flow_2, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
    x = concatenate([warped_mov, flow_2_up])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x, x_mov])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_1 = add([x, flow_2_up], name='flow_1')
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
    warped_moving_3 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_3', indexing='ij')([mov_down_4, flow_3])
    warped_moving_4 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_4', indexing='ij')([mov_down_8, flow_4])
    
    return Model(inputs=[fixed, moving, mov_down_2, mov_down_4, mov_down_8], outputs=[flow_1,flow_1, warped_moving_1, 
                                                                                      flow_2,flow_2, warped_moving_2, 
                                                                                      flow_3,flow_3, warped_moving_3, 
                                                                                      flow_4,flow_4, warped_moving_4])


import tensorflow as tf
import tensorflow.keras.layers as KL
from tensorflow.keras.layers import Conv3D, LeakyReLU, UpSampling3D, concatenate, add

# 1. 3D 空间分辨率自适应插值辅助函数 (Trilinear Resize)
def resize_3d_tensor(x, target_shape):
    """
    将形状为 [B, D, H, W, C] 的 3D 张量缩放到 target_shape (D_t, H_t, W_t)
    """
    B = tf.shape(x)[0]
    C = x.shape[-1]
    
    # A. 缩放高度和宽度：将 D 堆叠到 batch 维度进行 2D 双线性插值
    # [B*D, H, W, C]
    x_2d = tf.reshape(x, [-1, tf.shape(x)[2], tf.shape(x)[3], C])
    x_2d_resized = tf.image.resize(x_2d, [target_shape[1], target_shape[2]], method='bilinear')
    # [B, D, H_t, W_t, C]
    x_3d = tf.reshape(x_2d_resized, [B, tf.shape(x)[1], target_shape[1], target_shape[2], C])
    
    # B. 缩放深度：将 H_t 和 W_t 堆叠到 batch 维度，在 1D 上进行插值
    # [B, H_t, W_t, D, C]
    x_3d_perm = tf.transpose(x_3d, perm=[0, 2, 3, 1, 4])
    x_depth = tf.reshape(x_3d_perm, [-1, tf.shape(x_3d_perm)[3], C])
    x_depth_3d = tf.expand_dims(x_depth, axis=2) # [B*H_t*W_t, D, 1, C]
    x_depth_resized = tf.image.resize(x_depth_3d, [target_shape[0], 1], method='bilinear')
    x_depth_resized = tf.squeeze(x_depth_resized, axis=2) # [B*H_t*W_t, D_t, C]
    
    # 重构回 [B, D_t, H_t, W_t, C]
    out = tf.reshape(x_depth_resized, [B, target_shape[1], target_shape[2], target_shape[0], C])
    out = tf.transpose(out, perm=[0, 3, 1, 2, 4])
    return out


# 2. SE 通道注意力模块
def se_block_3d_keras(x, reduction=16):
    channels = x.shape[-1]
    hidden = max(channels // reduction, 4)
    # 3D 全局平均池化
    w = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    w = Conv3D(hidden, 1, use_bias=False, activation='relu')(w)
    w = Conv3D(channels, 1, use_bias=False, activation='sigmoid')(w)
    return x * w


# 3. Keras 双通道自适应权重分配层
class AdaptiveParameterLearningKeras(tf.keras.layers.Layer):
    def __init__(self, num_features, num_channels, **kwargs):
        super().__init__(**kwargs)
        self.num_features = num_features
        self.num_channels = num_channels
        self.fc = tf.keras.Sequential([
            KL.Dense(num_channels * num_features),
            KL.ReLU(),
            KL.Dense(num_channels),
            KL.ReLU(),
            KL.Dense(num_channels * num_features)
        ])

    def call(self, features):
        batch_size = tf.shape(features[0])[0]
        global_stats = []
        for f in features:
            avg_pool = tf.reduce_mean(f, axis=[1, 2, 3])
            max_pool = tf.reduce_max(f, axis=[1, 2, 3])
            pooled = tf.concat([avg_pool, max_pool], axis=-1)
            global_stats.append(pooled)
        
        global_stats = tf.concat(global_stats, axis=-1)
        weights = self.fc(global_stats)
        weights = tf.reshape(weights, [batch_size, 1, 1, 1, self.num_features, self.num_channels])
        weights = tf.nn.softmax(weights, axis=4) # 在 num_features 维度进行 softmax
        return weights


# 4. Keras 3D 特征适配器
def FeatureAdapter3D_Keras(in_channels_C, out_channels):
    """
    接收 [B, D, S, H, W, C] 格式的大模型特征，将其融合并消除跨片断层
    S 代表相邻切片堆叠（例如 3 片）
    """
    def layer(x):
        # 将切片维度 S 和通道维度 C 合并
        # 转换至：[B, D, H, W, S, C]
        x = tf.transpose(x, perm=[0, 1, 3, 4, 2, 5])
        shape = tf.shape(x)
        # 合并通道：[B, D, H, W, S * C]
        x = tf.reshape(x, [shape[0], shape[1], shape[2], shape[3], 3 * in_channels_C])
        
        # 1x1x1 卷积融合通道
        x = Conv3D(out_channels, 1, padding='same', kernel_initializer='he_uniform')(x)
        # 3x3x3 空间平滑
        x = Conv3D(out_channels, 3, padding='same', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = LeakyReLU(0.2)(x)
        return x
    return layer


# 5. Keras 3D 融合层
def FusionBlock3D_Keras(out_channels, kernel_size=3):
    def layer(x):
        x = Conv3D(out_channels, kernel_size, padding='same', kernel_initializer='he_uniform')(x)
        x = LeakyReLU(0.2)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        return x
    return layer


# 6. Keras 大模型特征多尺度融合接口
def sam_feature_fusion_level_keras(R_i, m_feat, f_feat, enc_nf_i, scale_name):
    """
    R_i: 主干解码器的原生特征 [B, D, H, W, C]
    m_feat: 移动图像的大模型特征 [B, D_sam, 3, H_sam, W_sam, C_sam]
    f_feat: 固定图像的大模型特征 [B, D_sam, 3, H_sam, W_sam, C_sam]
    """
    if scale_name == '128':
        adapter = FeatureAdapter3D_Keras(in_channels_C=32, out_channels=96)
    elif scale_name == '64':
        adapter = FeatureAdapter3D_Keras(in_channels_C=64, out_channels=192)
    elif scale_name == '32':
        adapter = FeatureAdapter3D_Keras(in_channels_C=256, out_channels=768)
        
    m_adapted = adapter(m_feat)
    f_adapted = adapter(f_feat)
    
    # 动态匹配主干特征 R_i 的空间分辨率
    target_shape = R_i.shape[1:4] # (D, H, W)
    m_resized = resize_3d_tensor(m_adapted, target_shape)
    f_resized = resize_3d_tensor(f_adapted, target_shape)
    
    # 通道拼接与 SE 权重筛选
    sam_concat = tf.concat([m_resized, f_resized], axis=-1)
    sam_weighted = se_block_3d_keras(sam_concat, reduction=16)
    
    S_joint = Conv3D(enc_nf_i, 1, padding='same', kernel_initializer='he_uniform')(sam_weighted)
    S_joint = LeakyReLU(0.2)(S_joint)
    S_joint = tf.keras.layers.BatchNormalization()(S_joint)
    
    # 自适应 Softmax 双通路权重计算
    apl = AdaptiveParameterLearningKeras(num_features=2, num_channels=enc_nf_i)
    weights = apl([R_i, S_joint])
    w_R = weights[:, :, :, :, 0, :]
    w_S = weights[:, :, :, :, 1, :]
    
    R_i_weighted = R_i * w_R
    S_joint_weighted = S_joint * w_S
    
    x = tf.concat([R_i_weighted, S_joint_weighted], axis=-1)
    out = FusionBlock3D_Keras(enc_nf_i, kernel_size=3)(x)
    return out
# Registration step L=4 (集成大模型特征自适应融合外挂版)
# def NICE_Net_L44(vol_size, channels=1):

#     # 1. 基础图像输入
#     fixed = Input(shape=[*vol_size, channels])
#     moving = Input(shape=[*vol_size, channels])
    
#     Down_size = [int(i*1/2) for i in vol_size]
#     mov_down_2 = Input(shape=[*Down_size, channels])
    
#     Down_size = [int(i*1/4) for i in vol_size]
#     mov_down_4 = Input(shape=[*Down_size, channels])
    
#     Down_size = [int(i*1/8) for i in vol_size]
#     mov_down_8 = Input(shape=[*Down_size, channels])
    
#     # 🌟 2. 新增大模型特征输入 (Channel-Last 格式)
#     # [Batch, D_sam, 3, H_sam, W_sam, C_sam]
#     m_feat_128 = Input(shape=[None, 3, None, None, 32], name='m_feat_128')
#     m_feat_64  = Input(shape=[None, 3, None, None, 64], name='m_feat_64')
#     m_feat_32  = Input(shape=[None, 3, None, None, 256], name='m_feat_32')
    
#     f_feat_128 = Input(shape=[None, 3, None, None, 32], name='f_feat_128')
#     f_feat_64  = Input(shape=[None, 3, None, None, 64], name='f_feat_64')
#     f_feat_32  = Input(shape=[None, 3, None, None, 256], name='f_feat_32')
    
#     # Encoder
#     x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
#     # Decoder 
#     x = concatenate([x_fix_5, x_mov_5])
#     x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_5 = LeakyReLU(0.2)(x)
    
#     #  registration step 1 (1/8 尺寸)
#     x = UpSampling3D()(x_5)
#     x = concatenate([x_fix_4, x, x_mov_4])
#     x_4 = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_4 = LeakyReLU(0.2)(x_4)
    
#     # 【特征注入 1】融合 32 尺度大模型特征 (通道数为 64)
#     x_4_fused = sam_feature_fusion_level_keras(x_4, m_feat_32, f_feat_32, enc_nf_i=64, scale_name='32')
    
#     x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_4_fused)
#     x = LeakyReLU(0.2)(x)
#     flow_4 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_4')(x)   
    
#     #  registration step 2 (1/4 尺寸)
#     flow_4_up = trf_resize(flow_4, 1/2)
#     warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_4, flow_4_up])
#     x = concatenate([warped_mov, flow_4_up])
#     x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_mov = LeakyReLU(0.2)(x)
    
#     x = UpSampling3D()(x_4_fused) # 使用融合后的 x_4 特征
#     x = concatenate([x_fix_3, x, x_mov])
#     x_3 = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_3 = LeakyReLU(0.2)(x_3)
    
#     # 🌟【特征注入 2】融合 64 尺度大模型特征 (通道数为 32)
#     x_3_fused = sam_feature_fusion_level_keras(x_3, m_feat_64, f_feat_64, enc_nf_i=32, scale_name='64')
    
#     x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_3_fused)
#     x = LeakyReLU(0.2)(x)
#     x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
#     flow_3 = add([x, flow_4_up], name='flow_3')
    
#     # 🌟 registration step 3 (1/2 尺寸)
#     flow_3_up = trf_resize(flow_3, 1/2)
#     warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_2, flow_3_up])
#     x = concatenate([warped_mov, flow_3_up])
#     x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_mov = LeakyReLU(0.2)(x)
    
#     x = UpSampling3D()(x_3_fused) # 使用融合后的 x_3 特征
#     x = concatenate([x_fix_2, x, x_mov])
#     x_2 = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_2 = LeakyReLU(0.2)(x_2)
    
#     # 🌟【特征注入 3】融合 128 尺度大模型特征 (通道数为 32)
#     x_2_fused = sam_feature_fusion_level_keras(x_2, m_feat_128, f_feat_128, enc_nf_i=32, scale_name='128')
    
#     x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2_fused)
#     x = LeakyReLU(0.2)(x)
#     x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
#     flow_2 = add([x, flow_3_up], name='flow_2')
    
#     # 🌟 registration step 4 (1/1 尺寸)
#     flow_2_up = trf_resize(flow_2, 1/2)
#     warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
#     x = concatenate([warped_mov, flow_2_up])
#     x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_mov = LeakyReLU(0.2)(x)
    
#     x = UpSampling3D()(x_2_fused) # 使用融合后的 x_2 特征
#     x = concatenate([x_fix_1, x, x_mov])
#     x_1 = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
#     x_1 = LeakyReLU(0.2)(x)
    
#     x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
#     x = LeakyReLU(0.2)(x)
#     x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
#     flow_1 = add([x, flow_2_up], name='flow_1')
    
#     # transform moving image
#     warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
#     warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
#     warped_moving_3 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_3', indexing='ij')([mov_down_4, flow_3])
#     warped_moving_4 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_4', indexing='ij')([mov_down_8, flow_4])
    
#     # 🌟 将大模型特征作为输入传入计算图
#     return Model(inputs=[fixed, moving, mov_down_2, mov_down_4, mov_down_8,
#                          m_feat_128, m_feat_64, m_feat_32,
#                          f_feat_128, f_feat_64, f_feat_32], 
#                  outputs=[flow_1, flow_1, warped_moving_1, 
#                           flow_2, flow_2, warped_moving_2, 
#                           flow_3, flow_3, warped_moving_3, 
#                           flow_4, flow_4, warped_moving_4])

from Model.sam_fusion_module import feature_adapter_3d, sam_feature_fusion_keras

def NICE_Net_L44(vol_size, channels=1):

    # 1. 额外声明大模型的多尺度特征输入占位符 (与 Keras Input 机制兼容)
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    # 添加大模型输入占位符 (由于来自 PyTorch，所以最外层形状由 H, W 转换而得)
    moving_feat_128 = Input(shape=[None, 3, 32, 128, 128])
    moving_feat_64  = Input(shape=[None, 3, 64, 64, 64])
    moving_feat_32  = Input(shape=[None, 3, 256, 32, 32])
    
    fixed_feat_128  = Input(shape=[None, 3, 32, 128, 128])
    fixed_feat_64   = Input(shape=[None, 3, 64, 64, 64])
    fixed_feat_32   = Input(shape=[None, 3, 256, 32, 32])
    
    Down_size = [int(i*1/2) for i in vol_size]
    mov_down_2 = Input(shape=[*Down_size, channels])
    Down_size = [int(i*1/4) for i in vol_size]
    mov_down_4 = Input(shape=[*Down_size, channels])
    Down_size = [int(i*1/8) for i in vol_size]
    mov_down_8 = Input(shape=[*Down_size, channels])
    
    # 2. 运行双流编码器提取原生脑特征
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # 3. 变换适配大模型特征通道
    # ==========================================
    # 请在 NICENET_networks.py 中找到大模型投影部分并替换为：
    # ==========================================
    
    # 3. 变换适配大模型特征通道（显式传入目标分层配准尺度进行先置下采样，彻底封杀 OOM）
    # Scale 1/2 对应分辨率：[80, 96, 80]
    m_128 = feature_adapter_3d(moving_feat_128, 96, target_size=[80, 96, 80])
    f_128 = feature_adapter_3d(fixed_feat_128, 96, target_size=[80, 96, 80])
    
    # Scale 1/4 对应分辨率：[40, 48, 40]
    m_64  = feature_adapter_3d(moving_feat_64, 192, target_size=[40, 48, 40])
    f_64  = feature_adapter_3d(fixed_feat_64, 192, target_size=[40, 48, 40])
    
    # Scale 1/8 对应分辨率：[20, 24, 20]
    m_32  = feature_adapter_3d(moving_feat_32, 768, target_size=[20, 24, 20])
    f_32  = feature_adapter_3d(fixed_feat_32, 768, target_size=[20, 24, 20])

    # 4. 执行多尺度大模型自适应融合
    # Scale 1/2 (对应通道数 32)
    Renc_fused_2 = sam_feature_fusion_keras(concatenate([x_fix_2, x_mov_2]), m_128, f_128, 64)
    # Scale 1/4 (对应通道数 32)
    Renc_fused_3 = sam_feature_fusion_keras(concatenate([x_fix_3, x_mov_3]), m_64, f_64, 64)
    # Scale 1/8 (对应通道数 64)
    Renc_fused_4 = sam_feature_fusion_keras(concatenate([x_fix_4, x_mov_4]), m_32, f_32, 128)
    
    # 5. 解码器部分 (将原版的原生特征替换为对应的 Renc_fused)
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    # registration step 1
    x = UpSampling3D()(x_5)
    # 替换为 Renc_fused_4
    x = concatenate([Renc_fused_4, x])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_4)
    x = LeakyReLU(0.2)(x)
    flow_4 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_4')(x)   
    
    # registration step 2
    flow_4_up = trf_resize(flow_4, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_4, flow_4_up])
    x = concatenate([warped_mov, flow_4_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_4)
    # 替换为 Renc_fused_3
    x = concatenate([Renc_fused_3, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_3)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_3 = add([x, flow_4_up], name='flow_3')
    
    # registration step 3
    flow_3_up = trf_resize(flow_3, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_2, flow_3_up])
    x = concatenate([warped_mov, flow_3_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_3)
    # 替换为 Renc_fused_2
    x = concatenate([Renc_fused_2, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_2 = add([x, flow_3_up], name='flow_2')
    
    # registration step 4 (1/1 尺度，不参与大模型融合)
    flow_2_up = trf_resize(flow_2, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
    x = concatenate([warped_mov, flow_2_up])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x_mov_1, x, x_mov])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_1 = add([x, flow_2_up], name='flow_1')
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
    warped_moving_3 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_3', indexing='ij')([mov_down_4, flow_3])
    warped_moving_4 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_4', indexing='ij')([mov_down_8, flow_4])
    
    # 返回 Model 输入和输出
    return Model(inputs=[fixed, moving, mov_down_2, mov_down_4, mov_down_8, 
                         moving_feat_128, moving_feat_64, moving_feat_32,
                         fixed_feat_128, fixed_feat_64, fixed_feat_32], 
                 outputs=[flow_1, flow_1, warped_moving_1, 
                          flow_2, flow_2, warped_moving_2, 
                          flow_3, flow_3, warped_moving_3, 
                          flow_4, flow_4, warped_moving_4])


# Registration step L=3
def NICE_Net_L3(vol_size, channels=1):

    # inputs
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    Down_size = [int(i*1/2) for i in vol_size]
    mov_down_2 = Input(shape=[*Down_size, channels])
    
    Down_size = [int(i*1/4) for i in vol_size]
    mov_down_4 = Input(shape=[*Down_size, channels])
    
    # Encoder
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # Decoder
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_5)
    x = concatenate([x_fix_4, x, x_mov_4])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x) 
    
    # registration step 1
    x = UpSampling3D()(x_4)
    x = concatenate([x_fix_3, x, x_mov_3])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_3)
    x = LeakyReLU(0.2)(x)
    flow_3 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_3')(x)  
    
    # registration step 2
    flow_3_up = trf_resize(flow_3, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([mov_down_2, flow_3_up])
    x = concatenate([warped_mov, flow_3_up])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_3)
    x = concatenate([x_fix_2, x, x_mov])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_2 = add([x, flow_3_up], name='flow_2')
    
    # registration step 3
    flow_2_up = trf_resize(flow_2, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
    x = concatenate([warped_mov, flow_2_up])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x, x_mov])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_1 = add([x, flow_2_up], name='flow_1')
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
    warped_moving_3 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_3', indexing='ij')([mov_down_4, flow_3])
    
    return Model(inputs=[fixed, moving, mov_down_2, mov_down_4], outputs=[flow_1, flow_1, warped_moving_1, 
                                                                          flow_2, flow_2, warped_moving_2, 
                                                                          flow_3, flow_3, warped_moving_3])


# Registration step L=2
def NICE_Net_L2(vol_size, channels=1):

    # inputs
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    Down_size = [int(i*1/2) for i in vol_size]
    mov_down_2 = Input(shape=[*Down_size, channels])
    
    # Encoder
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # Decoder
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_5)
    x = concatenate([x_fix_4, x, x_mov_4])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x) 
    
    x = UpSampling3D()(x_4)
    x = concatenate([x_fix_3, x, x_mov_3])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)  
    
    # registration step 1
    x = UpSampling3D()(x_3)
    x = concatenate([x_fix_2, x, x_mov_2])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_2)
    x = LeakyReLU(0.2)(x)
    flow_2 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_2')(x)
    
    # registration step 2
    flow_2_up = trf_resize(flow_2, 1/2)
    warped_mov = nrn_layers.SpatialTransformer(interp_method='linear', indexing='ij')([moving, flow_2_up])
    x = concatenate([warped_mov, flow_2_up])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_mov = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x, x_mov])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    x = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5))(x)
    flow_1 = add([x, flow_2_up], name='flow_1')
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    warped_moving_2 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_2', indexing='ij')([mov_down_2, flow_2])
    
    return Model(inputs=[fixed, moving, mov_down_2], outputs=[flow_1, warped_moving_1, flow_2, warped_moving_2])


# Registration step L=1, NICE-Net is degraded as a baseline network without performing coarse-to-fine registration.
def NICE_Net_L1(vol_size, channels=1):
    
    # inputs
    fixed = Input(shape=[*vol_size, channels])
    moving = Input(shape=[*vol_size, channels])
    
    # Encoder
    x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5 = DualPath_Encoder(fixed, moving)
    
    # Decoder
    x = concatenate([x_fix_5, x_mov_5])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_5 = LeakyReLU(0.2)(x)
    
    x = UpSampling3D()(x_5)
    x = concatenate([x_fix_4, x, x_mov_4])
    x = Conv3D(64, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_4 = LeakyReLU(0.2)(x) 
    
    x = UpSampling3D()(x_4)
    x = concatenate([x_fix_3, x, x_mov_3])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_3 = LeakyReLU(0.2)(x)  
    
    x = UpSampling3D()(x_3)
    x = concatenate([x_fix_2, x, x_mov_2])
    x = Conv3D(32, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_2 = LeakyReLU(0.2)(x)
    
    # registration step 1
    x = UpSampling3D()(x_2)
    x = concatenate([x_fix_1, x, x_mov_1])
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x)
    x_1 = LeakyReLU(0.2)(x)
    
    x = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")(x_1)
    x = LeakyReLU(0.2)(x)
    flow_1 = Conv3D(3, 3, strides=1, padding='same', kernel_initializer=RandomNormal(mean=0.0, stddev=1e-5), name='flow_1')(x)
    
    # transform moving image
    warped_moving_1 = nrn_layers.SpatialTransformer(interp_method='linear', name='warped_mov_1', indexing='ij')([moving, flow_1])
    
    return Model(inputs=[fixed, moving], outputs=[flow_1, warped_moving_1])


########################################################
# modules
########################################################

def DualPath_Encoder(fixed, moving):
    
    # define layers
    Co_layer_1 = Conv3D(16, 3, strides=1, padding="same", kernel_initializer="he_uniform")
    Co_layer_2 = Conv3D(32, 3, strides=2, padding="same", kernel_initializer="he_uniform")
    Co_layer_3 = Conv3D(32, 3, strides=2, padding="same", kernel_initializer="he_uniform")
    Co_layer_4 = Conv3D(64, 3, strides=2, padding="same", kernel_initializer="he_uniform")
    Co_layer_5 = Conv3D(64, 3, strides=2, padding="same", kernel_initializer="he_uniform")
    
    # fixed image path
    x = Co_layer_1(fixed)
    x_fix_1 = LeakyReLU(0.2)(x)
    x = Co_layer_2(x_fix_1)
    x_fix_2 = LeakyReLU(0.2)(x)
    x = Co_layer_3(x_fix_2)
    x_fix_3 = LeakyReLU(0.2)(x)
    x = Co_layer_4(x_fix_3)
    x_fix_4 = LeakyReLU(0.2)(x)
    x = Co_layer_5(x_fix_4)
    x_fix_5 = LeakyReLU(0.2)(x)
    
    # moving image path
    x = Co_layer_1(moving)
    x_mov_1 = LeakyReLU(0.2)(x)
    x = Co_layer_2(x_mov_1)
    x_mov_2 = LeakyReLU(0.2)(x)
    x = Co_layer_3(x_mov_2)
    x_mov_3 = LeakyReLU(0.2)(x)
    x = Co_layer_4(x_mov_3)
    x_mov_4 = LeakyReLU(0.2)(x)
    x = Co_layer_5(x_mov_4)
    x_mov_5 = LeakyReLU(0.2)(x)
    
    return x_fix_1, x_mov_1, x_fix_2, x_mov_2, x_fix_3, x_mov_3, x_fix_4, x_mov_4, x_fix_5, x_mov_5


def nn_trf(vol_size, interp_method='nearest'):

    # input
    ndims = len(vol_size)
    subj_input = Input(shape=[*vol_size, 1])
    flow_input = Input(shape=[*vol_size, ndims])

    # transform
    warp_vol = nrn_layers.SpatialTransformer(interp_method=interp_method, indexing='ij')([subj_input, flow_input])   
    
    return Model(inputs=[subj_input, flow_input], outputs=[warp_vol])

    
########################################################
# Helper functions
########################################################

def trf_resize(trf, vel_resize):
    if vel_resize > 1:
        trf = nrn_layers.Resize(1/vel_resize)(trf)
        return Rescale(1 / vel_resize)(trf)

    else: # multiply first to save memory (multiply in smaller space)
        trf = Rescale(1 / vel_resize)(trf)
        return  nrn_layers.Resize(1/vel_resize)(trf)

    
class Rescale(Layer):
    """ 
    Keras layer: rescale data by fixed factor
    """

    def __init__(self, resize, **kwargs):
        self.resize = resize
        super(Rescale, self).__init__(**kwargs)

    def build(self, input_shape):
        super(Rescale, self).build(input_shape)  # Be sure to call this somewhere!

    def call(self, x):
        return x * self.resize 

    def compute_output_shape(self, input_shape):
        return input_shape
