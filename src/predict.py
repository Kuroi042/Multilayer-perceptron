from fn_split import x_train, x_valid, y_train, y_valid
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model , Layer

model = Model()
layer0 = Layer(23,20)
layer1 = Layer(20,10)
layer2 = Layer(10,2,activation="softmax")

model.createNetwork([layer0,layer1, layer2])

model.load_model("./saved_model.npy")
pred = model.predict(x_valid)
accuracy =  model.evaluate(x_valid, y_valid)
print(accuracy)