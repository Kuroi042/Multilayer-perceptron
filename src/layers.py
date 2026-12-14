from fn_split import x_train, x_valid, y_train, y_valid
from activations import sigmoid ,sigmoid_derivative ,softmax
import matplotlib.pyplot as plt
LR =0
import numpy as np
rng = np.random.default_rng(seed=42)

#big misunderstanding!! :
# in_feature in literally the number of feature each sample have
#for example we have 100 apple each apple has 100 feature inside a layer of30 neurons
#we declare layer(100,30) ,but if we want to declare a number of sample of 100 apple with 50 input feature
# we should use layer(50,30) , then use (100,50) in forwad function !!
class Layer:
    #input is the number of features
    def __init__(self, in_features, _neurons, activation =  "sigmoid" ):
        self.in_features = in_features
        self._neurons = _neurons
        self.activation = activation
        self._bias  = np.zeros((1,_neurons), dtype=float)
        ## create weight for each feature input in a neuron
        limit = np.sqrt(6 / (in_features + _neurons))

        self._weights = rng.uniform(
            -limit,
            limit,
            size=(in_features, _neurons)
        )
        self._bias = np.zeros((1, _neurons))
    
    def forward(self, x):
        # print(x.shape)
        # print("weight ", self._weights.shape)
        Z= (x @ self._weights) + self._bias # the wighted sum !
        A = (self.sigmoid_act(Z)) if self.activation == "sigmoid" else softmax(Z)
        return Z , A

            
    def sigmoid_act(self,z):
            return sigmoid(z)
    def derived_sigmoid(self, A):
         return sigmoid_derivative(A)

    
class Model:
    def __init__(self):
         pass
    def createNetwork(self,Layers:list):
        self.network =  Layers
        return self.network
    
    def forward_propagation(self ,x_train):
        Activation=[]
        weighted_sum = []
        for i in self.network:
            Z , A  =i.forward( x_train)
            Activation.append(A)
            weighted_sum.append(Z)
            x_train = A
        return weighted_sum , Activation
    
    def compute_loss(self, A2 , y_train):
        save = np.clip(A2, 0.0000001, 1) #prevent calculating log(0)
        Target = np.eye(2)[y_train]
        loss = Target * np.log(save)
        loss = -1 * (np.sum(loss, axis=1))      
        loss =  np.mean(loss)
        return loss
    
    def save_model(self,path="./saved_model.npy"):
        parameters = {
            "weights": [L._weights for L in self.network],
            "biases": [L._bias for L in self.network],
            "architecture": [
                (L.in_features, L._neurons, L.activation)
                for L in self.network
            ]
        }
        np.save(path, parameters)
        print(f"Model saved to {path}")


    def backward_propagation(self, A, Lr , y_train, x_train):
        
        Target,N = np.eye(2)[y_train], len(y_train)
        i  = len(self.network)
        dw, dz, db = [None]*i, [None]*i, [None]*i
        i-=1
        for L in reversed(self.network):
            
            #weights
            if i == len(self.network)-1: #outputlayer 
                dz[i] = (A[i]-Target)/N
            else: #hiddern layers
                dz[i] = dz[i+1] @ self.network[i+1]._weights.T * sigmoid_derivative(A[i])
                        # Calculate dw
            if i > 0:
                dw[i] = A[i-1].T @ dz[i]  #we use the previews A
            else:
                dw[i] = x_train.T @ dz[i]
            #biase
            db[i] = np.sum(dz[i], axis=0, keepdims=True)
            i -=1
        for  i in range(len(self.network)):
            L = self.network[i]
            Wnew =  L._weights - Lr * dw[i]
            Bnew  =  L._bias - Lr*db[i]
            L._weights = Wnew
            L._bias = Bnew

    def fit(self, LR, x_train, y_train, epochs, x_valid, y_valid):
        history, val_history, train_acc, val_acc = [], [], [], []
        x_train = np.asarray(x_train, dtype=float)
        y_train = np.asarray(y_train)
        for epoch in range(epochs):
            Z,A  =  self.forward_propagation(x_train)
            A2= A[-1]
            loss = self.compute_loss(A2,y_train)
            history.append(loss)
            self.backward_propagation(A,LR, y_train, x_train)
            Z,V = self.forward_propagation(x_valid)
            V2 = V[-1]
            ValidLoss = self.compute_loss(V2, y_valid)
            val_history.append(ValidLoss)
            t_accuracy = (np.mean(np.argmax(A2, axis=1) == y_train))
            train_acc.append(t_accuracy)
            val_accuracy =(np.mean(np.argmax(V2, axis=1) == y_valid))
            val_acc.append(val_accuracy)
            if epoch % 10== 0:
                print(f"epoch: {epoch} | accuracy: {t_accuracy:.4f} |loss: {loss:.4f} | Val_accuracy: {val_accuracy:.4f} | val_Loss: {ValidLoss:.4f}")

        return history , val_history ,train_acc, val_acc

    def predict(self, x):
        _, A = self.forward_propagation(x)
        return np.argmax(A[-1], axis=1)

        
    def evaluate(self, x, y):
        return np.mean(self.predict(x) == y)

    def Fullplot(self, history, val_history, train_acc=None, val_acc=None):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))

        #  loss
        ax[0].plot(history, label="train")
        ax[0].plot(val_history, label="valid")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
        ax[0].set_title("Loss"); ax[0].legend()
        # accuracy
        if train_acc is not None:
            ax[1].plot(train_acc, label="train")
            ax[1].plot(val_acc, label="valid")
            ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
            ax[1].set_title("Accuracy"); ax[1].legend()
        plt.tight_layout()
        plt.show()

    def load_model(self, path="./saved_model.npy"):
        parameters = np.load(path, allow_pickle=True).item()
        for i, layer in enumerate(self.network):
            layer._weights = parameters["weights"][i]
            layer._bias = parameters["biases"][i]
        print(f"Model loaded from {path}")

# layer0 = Layer(23,20)
# layer1 = Layer(20,10)
# layer2 = Layer(10,2,activation="softmax")


# model = Model()
# model.createNetwork([layer0,layer1, layer2])

# z , a = model.forward_propagation(x_train)
# model.1(a[-1], y_train)
# history , val_history ,train_acc,val_acc = model.fit( 0.3, x_train, y_train, 1000, x_valid, y_valid)
# model.save_model("./saved_model.npy")
# model.load_model("./saved_model.npy")

# accuracy =  model.evaluate(x_valid)
# pred = model.predict(x_valid)
# accuracy =  model.evaluate(x_valid, y_valid)
# print(accuracy)
# model.Fullplot(history, val_history,train_acc,val_acc)


# Target = np.eye(2)[y_train]
# print(y_train.shape)
# print(f"A1 shape {A1.shape}")
# print(f"Target shape {Target.shape}")
# L =layer2.CCEntropy(A2,y_train) ##* we will need it later in the training History
# print(f"Loss {L}")
# dz2 = (A2-Target)/455 ##A-Traget/455 its  === Dz2  --> the The output error:
# print(f"dz2 shape {dz2.shape}")
# print(f"AT {A1.transpose().shape}")# we use A1 output before softmax #*A1ᵀ
# Dw2 = A1.transpose() @ dz2 # dW2 = A1ᵀ @ dZ2 , multiply by the input A2
# print(f"Dw2 {Dw2.shape}")
# ###*calculating the baises db2
# #* blame = input × mistake   1*dz2
# db2 = np.sum(dz2, axis=0, keepdims=True)## we sum the errors of all 455 samples , for each neurons

# print(db2.shape)
# print(f"bias = {layer2._bias.shape} weights {layer2._weights.shape}")
# ##lets calculate the new weights W2 and new Bias B2
# Wnew =  layer2._weights - 0.01 * Dw2
# Bnew  =  layer2._bias - 0.01*db2
# layer2._bias = Bnew 
# layer2._weights =  Wnew  
# Z , A2= layer2.forward(A1)
# L =layer2.CCEntropy(A2,y_train) 
# # print(f"Bnew {Bnew} Wnew {Wnew}")
# print(f"Loss {L}")














# A1 → (455, 10)
# A2 → (455, 2)
# dz2 → (455, 2)
# dW2 → (10, 2)

# Layer	Input shape	Weight shape	Output shape
# Layer 0	(100, 30)	(30, 20)	(100, 20)
# Layer 1	(100, 20)	(20, 10)	(100, 10)
# Layer 2	(100, 10)	(10, 2) 	(100, 2)

# Wnext =  (prev layer neurons , current layer neurons)


### the plain gredient descent has weak spots
##
