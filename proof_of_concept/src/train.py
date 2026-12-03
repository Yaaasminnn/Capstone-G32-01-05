import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import json

# read parameters from json
# set those values 
with open("config.json", "r") as f:
    config = json.load(f)
# configuration data
# test-train-validation split
test = config["test_percentage"]#0.2
validation = config["validation_percentage"]#0.2
epochs= config["epochs"]#150 # number of runs through our data 
step_size = config["step_size"]#1e-4 # how much we adjust each weight during runs 
patience = config["patience"]#5

# makes numpy easy to read
np.set_printoptions(precision=3, suppress=True)

df = pd.read_csv("aggregate.csv")

df = df.drop(columns=["dataid", "car1"])  # remove this so the model cant memorize houses
df = df.fillna(0)

# section off input and output. EV represents ev demand which is what we want to predict 
features = df.drop(columns=["EV"])
labels = df["EV"]
# we use the last 20% as an evaluation
x_train, x_test, y_train, y_test = train_test_split(
    features.values.astype("float32"),
    labels.values.astype("float32"),
    test_size=test,
    random_state=42  # todo what is this
)

# normalize training data
normalize = layers.Normalization()
normalize.adapt(x_train)

# model setup
model = tf.keras.Sequential([
    normalize,
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1)
])
model.compile( # optimizations made during training 
    loss="mse",
    optimizer=tf.keras.optimizers.Adam(step_size),
    metrics=["mae"]
)

# prevents overfitting
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=patience,
    restore_best_weights=True
)

history = model.fit( # trains the model, uses 20% of the training data as validation 
    x_train, y_train,
    validation_split=validation,
    epochs=epochs,
    batch_size=32,
    callbacks=[early_stop]
)

# displays error and compares the model predictions with the real data 
test_loss, test_mae = model.evaluate(x_test, y_test)
print(f"\n\nTest Mean-Squared Error: {test_loss:.3f} | Test Mean Absolute Error: {test_mae:.3f}")
predictions = model.predict(x_test).flatten()
print(np.c_[y_test, predictions])

# save the model
model.save("model.keras")

# plot it
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.show()

