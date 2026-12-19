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
    
    def save_model(self, path, loss, accuracy):
        data = {
            "architecture": [(L.in_features,L._neurons, L.activation) for L in self.network],
            "weights": [L._weights for L in self.network],
            "biases": [L._bias for L in self.network],
            "loss": loss,
            "accuracy": accuracy,
        }
        np.save(path, data)
        print(f"Model saved to {path}")



    def backward_propagation(self, A, Lr , y_train, x_train, optimizer):
        
        Target,N = np.eye(2)[y_train], len(y_train)
        i  = len(self.network)
        dw, dz, db = [None]*i, [None]*i, [None]*i
        i-=1
        for L in reversed(self.network):
            
            #weights
            if i == len(self.network)-1: #outputlayer 
        #we calculate the "output-layer" gradient for every sample in the batch 
                dz[i] = (A[i]-Target)/N ## the blame
            else: #hiddern layers
                #think of it like a megaphone to 
                dz[i] = dz[i+1] @ self.network[i+1]._weights.T * sigmoid_derivative(A[i])
                #tuurn it into Z raw and without sigmoid
            # like splitting a restaurant bill after a bad meal:
            if i > 0: #is output layer A.T@dz we use hidden layer i-1 output
                dw[i] = A[i-1].T @ dz[i]  #we use the previews A
            else:
                dw[i] = x_train.T @ dz[i]
            #biase
            db[i] = np.sum(dz[i], axis=0, keepdims=True)
            i -=1
        if optimizer == "rmsprop":
            self.rmsprop_update(dw, db, Lr)  
        else:
            for  i in range(len(self.network)):
                L = self.network[i]
                Wnew =  L._weights - Lr * dw[i]
                Bnew  =  L._bias - Lr*db[i]
                L._weights = Wnew
                L._bias = Bnew

    def fit(self, LR, x_train, y_train, epochs, x_valid, y_valid,optimizer,
            patience=30, batch_size=32):

        history, val_history, train_acc, val_acc = [], [], [], []

        x_train = np.asarray(x_train, dtype=float)
        y_train = np.asarray(y_train)
        x_valid = np.asarray(x_valid, dtype=float)
        y_valid = np.asarray(y_valid)

        best, wait, best_weights = float("inf"), 0, None

        for epoch in range(epochs):

            # Shuffle training data
            indices = np.random.permutation(len(x_train))
            x_shuffled = x_train[indices]
            y_shuffled = y_train[indices]

            # Mini-batch training
            for i in range(0, len(x_train), batch_size):
                end = i + batch_size

                x_batch = x_shuffled[i:end]
                y_batch = y_shuffled[i:end]

                # Forward propagation
                Z, A = self.forward_propagation(x_batch)

                # Backward propagation + weight update
                self.backward_propagation(A, LR, y_batch, x_batch,optimizer)

            # Evaluate the entire training set
            _, A = self.forward_propagation(x_train)
            A2 = A[-1]# last element to compute loss

            loss = self.compute_loss(A2, y_train)
            history.append(loss)
            #compare with target
            t_accuracy = np.mean(np.argmax(A2, axis=1) == y_train)
            train_acc.append(t_accuracy)

            _, V = self.forward_propagation(x_valid)

            V2 = V[-1]

            ValidLoss = self.compute_loss(V2, y_valid)
            val_history.append(ValidLoss)

            val_accuracy = np.mean(np.argmax(V2, axis=1) == y_valid)
            val_acc.append(val_accuracy)

            if epoch % 10 == 0:
                print(
                    f"epoch: {epoch} | accuracy: {t_accuracy:.4f} "
                    f"| loss: {loss:.4f} "
                    f"| Val_accuracy: {val_accuracy:.4f} "
                    f"| val_Loss: {ValidLoss:.4f}"
                )

            # Early stopping
            if patience is not None:
                if ValidLoss < best: #return False
                    best, wait = ValidLoss, 0

                    best_weights = [
                        (L._weights.copy(), L._bias.copy())
                        for L in self.network
                    ]
                else: #ValidLoss <best
                    wait += 1

                    if wait >= patience:
                        print(
                            f"early stop at epoch {epoch} "
                            f"| best val_loss {best:.4f}"
                        )
                        break

        # Restore the best weights
        if best_weights is not None:
            for L, (w, b) in zip(self.network, best_weights):
                L._weights, L._bias = w, b

        return history, val_history, train_acc, val_acc

    

    def predict(self, x):
        _, A = self.forward_propagation(x)
        return np.argmax(A[-1], axis=1)

    def evaluate(self, x, y):
        _, A = self.forward_propagation(x)
        loss = self.compute_loss(A[-1], y)
        
        accuracy = np.mean(np.argmax(A[-1], axis=1) == y)
        print(f"Loss :{loss} \nAccuracy: {accuracy}")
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
            p = np.load(path, allow_pickle=True).item()
            self.network = [Layer(i, n, a) for (i, n, a) in p["architecture"]]
            for layer, w, b in zip(self.network, p["weights"], p["biases"]):
                layer._weights = w
                layer._bias = b
            print(f"Model loaded from {path}")




    def rmsprop_update(self, dw, db, lr, rho=0.9, nonzero=1e-8):
        for i, L in enumerate(self.network):
            #create the memory
            if not hasattr(L, "vweight"):
                L.vweight = np.zeros_like(L._weights)
                L.vbias = np.zeros_like(L._bias)
            #combination 0.9vw +0.1dw
            L.vweight = rho * L.vweight + (1 - rho) * dw[i] ** 2
            L.vbias = rho * L.vbias + (1 - rho) * db[i] ** 2
            #updated weights using (0.1+0.9)vweight devision
            L._weights = L._weights - lr * dw[i] / (np.sqrt(L.vweight) + nonzero)
            L._bias    = L._bias    - lr * db[i] / (np.sqrt(L.vbias) + nonzero)


