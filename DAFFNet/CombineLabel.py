import nibabel as nib 
import numpy as np
import glob

#     'superior frontal gyrus',         # 116,117,82,83
#     'middle frontal gyrus',           # 72,73
#     'inferior frontal gyrus',# 92,93,130,131,90,91
#     'precentral gyrus',               # 110,111,80,81
#     'middle orbitofrontal gyrus',     # 76,77
#     'lateral orbitofrontal gyrus',    # 66,67
#     'gyrus rectus',                   # 58,59
#     'postcentral gyrus',              # 104,105,78,79
#     'superior parietal gyrus',        # 124,125
#     'supramarginal gyrus',            # 120,121
#     'angular gyrus',                  # 42,43
#     'precuneus',                      # 96,97
#     'superior occipital gyrus',       # 122,123
#     'middle occipital gyrus',         # 74,75
#     'inferior occipital gyrus',       # 60,61
#     'cuneus',                         # 48,49
#     'superior temporal gyrus',        # 126,127
#     'middle temporal gyrus',          # 84,85
#     'inferior temporal gyrus',        # 62,63
#     'parahippocampal gyrus',          # 98,99
#     'lingual gyrus',                  # 64,65
#     'fusiform gyrus',                 # 56,57,88,89
#     'insular cortex',                 # 38,39,100,101
#     'cingulate gyrus',                # 36,37,68,69,94,95
#     'caudate',                        # 8,9
#     'putamen',                        # 25,26
#     'hippocampus'                     # 17,18


# 1	Middle Frontal Gyrus	72,73	保留原分类
# 2	Superior Frontal Gyrus (Medial)	82,83	保留原分类
# 3	Inferior Frontal Gyrus - Opercular	90,91	新增细分：额下回岛盖部
# 4	Inferior Frontal Gyrus - Orbital	92,93	新增细分：额下回眶部
# 5	Inferior Frontal Gyrus - Triangular	130,131	新增细分：额下回三角部
# 6	Precentral Gyrus	80,81,110,111	合并内侧段(MPrG)
# 7	Postcentral Gyrus	78,79,104,105	合并内侧段(MPoG)
# 8	Supplementary Motor Area	118,119	新增关键运动区
# 9	Angular Gyrus	42,43	保留原分类
# 10	Precuneus	96,97	保留原分类
# 11	Superior Parietal Lobule	124,125	新增顶叶重要亚区
# 12	Supramarginal Gyrus	120,121	新增顶叶关键区
# 13	Cuneus	48,49	保留原分类
# 14	Lingual Gyrus	64,65	保留原分类
# 15	Middle Occipital Gyrus	74,75	新增枕叶亚区
# 16	Inferior Occipital Gyrus	60,61	新增枕叶亚区
# 17	Middle Temporal Gyrus	84,85	保留原分类
# 18	Superior Temporal Gyrus	126,127	保留原分类
# 19	Inferior Temporal Gyrus	62,63	保留原分类
# 20	Fusiform Gyrus	56,57,88,89	合并颞枕部梭状回
# 21	Parahippocampal Gyrus	98,99	新增边缘系统结构
# 22	Insular Cortex	38,39,100,101	合并前后岛叶
# 23	Anterior Cingulate Gyrus	36,37	新增扣带回前部
# 24	Posterior Cingulate Gyrus	94,95	新增扣带回后部
# 25	Caudate	8,9	保留原分类
# 26	Putamen	25,26	保留原分类
# 27	Thalamus	27,28	新增关键深部核团
# 28 Hippocampus 17 18


def CombineLableFunction(Image,LabelList,LabelNum):
    result = np.zeros((160,192,160))
    for i in LabelList:
        Mask = Image == i
        Mask = Mask.astype(np.float32) 
        result += Mask
    result = LabelNum * result
    return result

if __name__ == '__main__':

    atlas = nib.load("../data/OASIS3/133/OAS30981_MR_d0074-reorient-n3-stripped-n3.nii.gz")
    atlas_vol = atlas.get_fdata()
    affine = atlas.affine.copy()
    LabelPath = glob.glob('../data/OASIS3/133/label/*.nii.gz')
    LabelDir = {'Middle Frontal Gyrus':[72,73], 'Superior Frontal Gyrus':[82, 83],
                 'Opercular':[90,91], 'Orbital':[92,93],
                 'Triangular':[130,131], 'Precentral Gyrus':[80,81,110,111],
                 'Postcentral Gyrus':[78,79,104,105],'Supplementary Motor Area':[118,119],
                 'Angular Gyrus':[42,43],'Precuneus':[96,97],
                 'Superior Parietal Lobule':[124,125],'Supramarginal Gyrus':[120,121],
                 'Cuneus':[48,49],'Lingual Gyrus':[64,65],
                 'Middle Occipital Gyrus':[74,75],'Inferior Occipital Gyrus':[60,61],
                 'Middle Temporal Gyrus':[84,85],'Superior Temporal Gyrus':[126,127],
                 'Inferior Temporal Gyrus':[62,63],'Fusiform Gyrus':[56,57,88,89],
                 'Parahippocampal Gyrus':[98,99],'Insular Cortex':[38,39,100,101],
                 'Anterior Cingulate Gyrus':[36,37],'Posterior Cingulate Gyrus':[94,95],
                 'Caudate':[8,9],'Putamen':[25,26],'Thalamus':[27,28],'Hippocampus':[17,18]
                 
                  }
    LabelNameList = ['Middle Frontal Gyrus', 'Superior Frontal Gyrus',
                 'Opercular', 'Orbital',
                 'Triangular', 'Precentral Gyrus',
                 'Postcentral Gyrus','Supplementary Motor Area',
                 'Angular Gyrus','Precuneus',
                 'Superior Parietal Lobule','Supramarginal Gyrus',
                 'Cuneus','Lingual Gyrus',
                 'Middle Occipital Gyrus','Inferior Occipital Gyrus',
                 'Middle Temporal Gyrus','Superior Temporal Gyrus',
                 'Inferior Temporal Gyrus','Fusiform Gyrus',
                 'Parahippocampal Gyrus','Insular Cortex',
                 'Anterior Cingulate Gyrus','Posterior Cingulate Gyrus',
                 'Caudate','Putamen','Thalamus','Hippocampus'
                     ]
    ProcessingNumber = 0
    for LableData in LabelPath:
        ProcessingNumber += 1
        DataPath = nib.load(LableData)
        Data = DataPath.get_fdata()
        CombineLable = np.zeros((160,192,160))
        for i in range(1,len(LabelNameList)+1):
            LabelName = LabelNameList[i-1]
            LabelList = LabelDir[LabelName]
            CombineLable += CombineLableFunction(Data,LabelList,i)
        NewLabelSavePath = LableData.replace('label','28label')  
        # NewLabelSavePath = '../data/LPBA_multi-label/combinelabel/' + LableData
        print(LableData)
        print(NewLabelSavePath)
        NewLabel = nib.Nifti1Image(CombineLable,affine)
        nib.save(NewLabel, NewLabelSavePath)
    print('Data processing number is {}'.format(ProcessingNumber))












# #Fixed
# import nibabel as nib 
# import numpy as np
# import glob

# # 1  middle frontal gyrus 72 73
# # 2  superior frontal gyrus medial segment 82 83
# # 3  inferior frontal gyrus 90 91 92 93 130 131
# # 4  precentral gyrus 110 111 80 81
# # 5  postcentral gyrus 104 105 78 79
# # 6  angular gyrus 42 43
# # 7  precuneus 96 97
# # 8  cuneus 48 49
# # 9  inferior temporal gyrus 62 63 
# # 10 middle temporal gyrus 84 85
# # 11 superior temporal gyrus 126 127
# # 12 Lingual gyrus 64 65
# # 13 caudate 8 9
# # 14 putamen 25 26
# # 15 Hippocampus 17 18

# def CombineLableFunction(Image,LabelList,LabelNum):
#     result = np.zeros((160,192,160))
#     for i in LabelList:
#         Mask = Image == i
#         Mask = Mask.astype(np.float32) 
#         result += Mask
#     result = LabelNum * result
#     return result

# if __name__ == '__main__':
#     LabelPath = glob.glob('../data/OASIS3_133/CropedTest/OAS30001_MR_d0129-133Label.nii.gz')
#     LabelDir = {'middle frontal gyrus':[72, 73], 'superior frontal gyrus medial segment':[82, 83],
#                  'inferior frontal gyrus':[90, 91, 92, 93, 130, 131], 'precentral gyrus':[110, 111, 80, 81],
#                  'postcentral gyrus':[104, 105, 78, 79], 'angular gyrus':[42, 43],
#                  'precuneus':[96, 97],'cuneus':[48, 49],
#                  'inferior temporal gyrus':[62, 63],'middle temporal gyrus':[84, 85],
#                  'superior temporal gyrus':[126, 127],'Lingual gyrus':[64, 65],
#                  'caudate':[8, 9],'putamen':[25, 26],
#                  'Hippocampus':[17, 18]
#                   }
#     LabelNameList = ['middle frontal gyrus', 'superior frontal gyrus medial segment', 'inferior frontal gyrus',
#                      'precentral gyrus', 'postcentral gyrus', 'angular gyrus',
#                      'precuneus', 'cuneus', 'inferior temporal gyrus',
#                      'middle temporal gyrus', 'superior temporal gyrus', 'Lingual gyrus',
#                      'caudate', 'putamen', 'Hippocampus'
#                      ]
#     ProcessingNumber = 0
#     for LableData in LabelPath:
#         ProcessingNumber += 1
#         DataPath = nib.load(LableData)
#         affine = DataPath.affine.copy()
#         Data = DataPath.get_fdata()
#         CombineLable = np.zeros((160,192,160))
#         for i in range(1,len(LabelNameList)+1):
#             LabelName = LabelNameList[i-1]
#             LabelList = LabelDir[LabelName]
#             CombineLable += CombineLableFunction(Data,LabelList,i)
#         NewLabelSavePath = '../data/OASIS3_133/CropedTest/OAS30001_MR_d0129-iBEAT-parcellation.nii.gz'
#         print(LableData)
#         print(NewLabelSavePath)
#         NewLabel = nib.Nifti1Image(CombineLable,affine)
#         nib.save(NewLabel, NewLabelSavePath)
#     print('Data processing number is {}'.format(ProcessingNumber))
