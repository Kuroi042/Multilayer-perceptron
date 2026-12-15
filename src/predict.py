from fn_split import x_train, x_valid, y_train, y_valid
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model
model = Model()
 
model.load_model("./saved_model.npy")
pred = model.predict(x_valid)
accuracy =  model.evaluate(x_valid, y_valid)
print(accuracy)