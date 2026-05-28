import numpy as np
import librosa
import torch
import laion_clap



# For Quantization, idk original repo had it
def int16_to_float32(x):
    return (x / 32767.0).astype('float32')


def float32_to_int16(x):
    x = np.clip(x, a_min=-1., a_max=1.)
    return (x * 32767.).astype('int16')



audio_model = laion_clap.CLAP_Module(enable_fusion=False)
audio_model.load_ckpt()

def gen_embedding(audio_path):
    audio_embed = audio_model.get_audio_embedding_from_filelist(
        x=[audio_path],   # must be a list
        use_tensor=False
    )

    return audio_embed[0]




