import numpy as np
import librosa
import torch
import laion_clap

from sklearn.metrics.pairwise import cosine_similarity



# For Quantization, idk original repo had it
def int16_to_float32(x):
    return (x / 32767.0).astype('float32')


def float32_to_int16(x):
    x = np.clip(x, a_min=-1., a_max=1.)
    return (x * 32767.).astype('int16')


# Audio Embedding Model
audio_model = laion_clap.CLAP_Module(enable_fusion=False)
audio_model.load_ckpt()





audio_files = [
    '/home/ayush/recommendation_system/audio_test/iris_goo_goo.mp3',
    '/home/ayush/recommendation_system/audio_test/madcon_beggin.mp3',
    '/home/ayush/recommendation_system/audio_test/maneskin_beggin.mp3',
    '/home/ayush/recommendation_system/audio_test/iris_cover.mp3'

]


audio_embed = audio_model.get_audio_embedding_from_filelist(
    x=audio_files,
    use_tensor=False
)

sim_matrix = cosine_similarity(audio_embed)

print("\nCosine Similarity Matrix:\n")
print(sim_matrix)
print("\nPairwise similarities:\n")

names = [
    "Iris",
    "Madcon Beggin",
    "Maneskin Beggin",
    "Iris Cover"
]

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        print(f"{names[i]} <-> {names[j]} = {sim_matrix[i][j]:.4f}")