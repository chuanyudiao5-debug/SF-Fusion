import numpy as np
import nibabel as nib
import glob
import os

base_data_dir = '/mnt/e3ef8c10-8778-416f-b630-481836b748c9/zhc/code/data/BraTS20_OASIS1/OASIS1/'
postname = '.nii.gz'
save_dir = '/mnt/e3ef8c10-8778-416f-b630-481836b748c9/zhc/code/data/BraTS20_OASIS1/OASIS1/train_160'
os.makedirs(save_dir, exist_ok=True)
test_names = glob.glob(base_data_dir + '/train/' + '*.nii')
test_names = sorted(test_names)

def pad_and_crop_3d_data(data, new_shape):
    # 获取数据的原始形状
    original_shape = np.array(data.shape)
    new_shape = np.array(new_shape)
    
    # 计算填充量
    pad_amount = (new_shape - original_shape) // 2
    extra_pad = (new_shape - original_shape) % 2

    # 如果新形状的某个维度小于原始形状，需要裁剪
    slices = []
    for i in range(3):
        if new_shape[i] < original_shape[i]:
            start = (original_shape[i] - new_shape[i]) // 2
            slices.append(slice(start, start + new_shape[i]))
        else:
            slices.append(slice(None))
    
    data = data[tuple(slices)]
    
    pad_width = [(0, 0) if new_shape[i] < original_shape[i] else (pad_amount[i], pad_amount[i] + extra_pad[i]) for i in range(3)]
    
    # 填充数据
    padded_data = np.pad(data, pad_width, mode='constant', constant_values=0)
    
    return padded_data

# 示例用法
count = 0
for DataPath in test_names:
    count += 1
    DataName = DataPath
    
    brats_img = nib.load(DataName)
    brats_Data = brats_img.get_fdata()
    print(f"Shape of the image: {brats_Data.shape}")
    print(f"Size of the image: {brats_Data.size}")
    
    new_shape = (160, 192, 160)  # 目标形状
    padded_data = pad_and_crop_3d_data(brats_Data, new_shape)
    
    affine = brats_img.affine
    header = brats_img.header

    padded_img = nib.Nifti1Image(padded_data, affine, header)

    original_name = os.path.basename(DataName)  # 提取原始文件名
    save_path = os.path.join(save_dir, original_name)  # 使用原始文件名保存

    nib.save(padded_img, save_path)
    print(f'Saved: {save_path}')

print('Data processing number is {}'.format(count))
