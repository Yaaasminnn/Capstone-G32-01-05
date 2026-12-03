import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split


# makes numpy easy to read
np.set_printoptions(precision=3, suppress=True)


# ['EV','air1','air2','air3','airwindowunit1','aquarium1','bathroom1','bathroom2','battery1,bedroom1,bedroom2,bedroom3,bedroom4,bedroom5,car1,car2,circpump1,clotheswasher1,clotheswasher_dryg1,dataid,diningroom1,diningroom2,dishwasher1,disposal1,drye1,dryg1,freezer1,furnace1,furnace2,garage1,garage2,heater1,heater2,heater3,housefan1,icemaker1,jacuzzi1,kitchen1,kitchen2,kitchenapp1,kitchenapp2,lights_plugs1,lights_plugs2,lights_plugs3,lights_plugs4,lights_plugs5,lights_plugs6,livingroom1,livingroom2,microwave1,office1,outsidelights_plugs1,outsidelights_plugs2,oven1,oven2,pool1,pool2,poollight1,poolpump1,pump1,range1,refrigerator1,refrigerator2,security1,sewerpump1,shed1,solar,solar2,sprinkler1,sumppump1,utilityroom1,venthood1,waterheater1,waterheater2,wellpump1,winecooler1

df = pd.read_csv("aggregate.csv")

df = df.drop(columns=["dataid"]) # remove this so the model cant memorize houses 
df = df.fillna(0)

# section off input and output. EV represents ev demand which is what we want to predict 
features = df.drop(columns=["EV"])
labels = df["EV"]
# we use the last 20% as an evaluation
x_train, x_test, y_train, y_test = train_test_split(
    features.values.astype("float32"),
    labels.values.astype("float32"),
    test_size=0.2,
    random_state=42 # todo what is this 
)

# normalize training data
normalize = layers.Normalization()
normalize.adapt(x_train)

model = tf.keras.Sequential([
    normalize,
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1)
])

model.compile(
    loss="mse",
    optimizer=tf.keras.optimizers.Adam(1e-3),
    metrics=["mae"]
)

# prevents overfitting
"""early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)"""

history = model.fit(
    x_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[]#early_stop]
)

test_loss, test_mae = model.evaluate(x_test, y_test)
print(f"Test Mean-Squared Error: {test_loss:.3f} | Test Mean Absolute Error: {test_mae:.3f}")

predictions = model.predict(x_test).flatten()
print(np.c_[y_test[:10] , predictions[:10]])



import matplotlib.pyplot as plt
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.show()


"""
#abalone_train.head()


abalone_features = abalone_train.copy()
abalone_labels = abalone_features.pop('EV') # we want to predict this value, so section it off 

# put it into a numpy array 
abalone_features = np.array(abalone_features)
abalone_features

# preprocessing of data 
normalize = layers.Normalization()
normalize.adapt(abalone_features)

# model
abalone_model = tf.keras.Sequential([
    normalize,
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

abalone_model.compile(loss=tf.keras.losses.MeanSquaredError(),optimizer = tf.keras.optimizers.Adam())

abalone_model.fit(abalone_features, abalone_labels, epochs=10) # train 

"""
