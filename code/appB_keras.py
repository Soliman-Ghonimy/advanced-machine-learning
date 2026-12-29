import os
os.environ["KERAS_BACKEND"] = "torch"   # before the import
import keras
import numpy as np
from sklearn.datasets import load_digits
from keras import layers

d = load_digits()
X, y = (d.data / 16).astype("float32"), d.target
keras.utils.set_random_seed(0)
order = np.random.default_rng(0).permutation(len(X))
te, tr = order[:450], order[450:]

x = keras.Input(shape=(64,))
h = layers.Dense(32, activation="relu")(x)
z = layers.Dense(10)(h)                 # the scores
model = keras.Model(x, z)

loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer=keras.optimizers.Adam(0.01), loss=loss,
              metrics=["accuracy"])
model.fit(X[tr], y[tr], batch_size=64, epochs=20, verbose=0)
E, right = model.evaluate(X[te], y[te], verbose=0)
print("test error: %.3f" % (1 - right))
print("weights of layer 1:", tuple(model.layers[1].kernel.shape))
