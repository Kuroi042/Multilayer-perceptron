from fn_split import x_train, x_valid, y_train, y_valid
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model , Layer


layer0 = Layer(23, 20)
layer1 = Layer(20, 10)
layer2 = Layer(10, 5)
layer3 = Layer(5, 3)
layer4 = Layer(3, 2, activation="softmax")

model = Model()
model.createNetwork([layer0,layer1, layer2,layer3, layer4])
history , val_history ,train_acc,val_acc = model.fit( 0.3, x_train, y_train, 1000, x_valid, y_valid)
model.Fullplot(history, val_history, train_acc, val_acc)
model.save_model("./saved_model.npy")