# pip install hmmlearn
import numpy as np
from hmmlearn import hmm

states, obs = ["Rainy", "Cloud", "Sunny"], ["Happy", "Sad"]

model = hmm.CategoricalHMM(n_components=3)
model.startprob_ = [0.2, 0.3, 0.5]
model.transmat_ = [[0.5, 0.3, 0.2], [0.4, 0.2, 0.4], [0.0, 0.3, 0.7]]
model.emissionprob_ = [[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]

seq = np.array([1, 1, 0]).reshape(-1, 1)
print("Observations:", [obs[i] for i in seq.ravel()])
hidden = model.predict(seq)                      # Viterbi decoding
print("Hidden states:", hidden, "->", [states[i] for i in hidden])
