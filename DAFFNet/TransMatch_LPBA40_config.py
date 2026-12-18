import ml_collections

def get_TransMatch_LPBA40_config():
    config = ml_collections.ConfigDict()
    config.patch_size = (4, 4, 4)
    config.in_chans = 2  # image + mask
    config.embed_dim = 96
    config.depths = (2, 2, 6, 2)
    config.num_heads = (1, 2, 4, 8)
    config.window_size = (5, 6, 5) # 根据 Train.py 中的默认值
    config.mlp_ratio = 4.
    config.qkv_bias = True
    config.drop_rate = 0.
    config.drop_path_rate = 0.1
    config.ape = False
    config.spe = False
    config.patch_norm = True
    config.use_checkpoint = True
    config.out_indices = (0, 1, 2, 3)
    config.pat_merg_rf = 4
    config.if_transskip = True
    config.if_convskip = True
    config.reg_head_chan = 16
    return config