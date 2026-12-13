from fn_split import x_train_, x_valid_, y_train, y_valid
from activations import sigmoid ,sigmoid_derivative ,softmax
import random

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
        self._weights = rng.standard_normal((in_features,_neurons))*0.01  #(number if input , Nueurons) 
    # accept the input shape of (input, features)
    def forward(self, x):
        # print(x.shape)
        # print("weight ", self._weights.shape)
        Z= (x @ self._weights) + self._bias # the wighted sum !
        A = (self.sigmoid_act(Z)) if self.activation == "sigmoid" else softmax(Z)
        return Z , A

    # def CCEntropy(self, Predicted , Target):
    #     save = np.clip(Predicted, 0.0000001, 1) #prevent calculating log(0)
    #     # Target    = [1, 0]
    #     # Predicted = [0.9, 0.1]
    #     # [1,0]*[log(0.9),log(0.1)] = [log(0.9),0 ]
    #     #see test.py 
    #     Target = np.eye(2)[Target]
    #     loss = Target * np.log(save)
    #     loss = -1 * (np.sum(loss, axis=1))      
    #     loss =  np.mean(loss)
    #     return loss
            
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
    def forward_propagation(self ,x_train_):
        Activation=[]
        weighted_sum = []
        for i in self.network:
            Z , A  =i.forward( x_train_)
            Activation.append(A)
            weighted_sum.append(Z)
            # print(f"Layerrrrr:{A.shape} {Z.shape}")
            # print(a)
            x_train_ = A
        return weighted_sum , Activation
    
    def compute_loss(self, A2 , y_train):
        save = np.clip(A2, 0.0000001, 1) #prevent calculating log(0)
        # Target    = [1, 0]
        # Predicted = [0.9, 0.1]
        # [1,0]*[log(0.9),log(0.1)] = [log(0.9),0 ]
        #see test.py 
        Target = np.eye(2)[y_train]
        loss = Target * np.log(save)
        loss = -1 * (np.sum(loss, axis=1))      
        loss =  np.mean(loss)
        print(loss)
        return loss
    
    def backward_propagation(self, A, y_train, x_train_):
        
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
                dw[i] = x_train_.T @ dz[i]
            
            print(f"Dw[i] {dw[i].shape}")
            #biase
            db[i] = np.sum(dz[i], axis=0, keepdims=True)
            print(db[i].shape)
            i -=1
        for  i in range(len(self.network)):
            L = self.network[i]
            Wnew =  L._weights - 0.01 * dw[i]
            Bnew  =  L._bias - 0.01*db[i]
            # print(f"Wnew {Wnew} ||| Bnew {Bnew}")
            L._weights = Wnew
            L._bias = Bnew

    



layer0 = Layer(23,20)
#newshape_input =  rng.standard_normal((100,30))100sample rows , 30 number feature cols 
# newshape_input =  rng.standard_normal((100,30))

newshape_input =  rng.standard_normal((100,30))
# print(newshape_input.shape)
#remmebre Z  = is the sigmoid output of AA 
# Z , A= layer0.forward(x_train_)
# print(f"A0 {A.shape} , z: {Z.shape}")

layer1 = Layer(20,10)
#
# Z , A1= layer1.forward(A) #use A output as input in te net forwad because is the 
####new input 
# print(f"A1 {A1.shape} , z: {Z.shape}")
# def createNetwork(Layers:list):
#      return Layers

layer2 = Layer(10,2,activation="softmax")
# Z , A2= layer2.forward(A1)

model = Model()
model.createNetwork([layer0,layer1, layer2])
print(len(model.network))
z , a = model.forward_propagation(x_train_)
model.compute_loss(a[-1], y_train)
model.backward_propagation(a,y_train,x_train_)
z , a = model.forward_propagation(x_train_)
model.compute_loss(a[-1], y_train)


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