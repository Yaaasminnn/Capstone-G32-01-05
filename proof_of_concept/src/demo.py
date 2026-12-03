import numpy as np
import pandas as pd
import tensorflow as tf

# load model
model = tf.keras.models.load_model("exports/model.1.0.keras")

# load and prep data
df = pd.read_csv("aggregate.csv")
df = df.drop(columns=["dataid", "car1"])
df = df.fillna(0)
x_new = df.drop(columns=["EV"], errors="ignore").values.astype("float32")

# run predictions on the data 
predictions = model.predict(x_new).flatten()
print(predictions)
