import numpy as np 
 
def sigmoid(x):
    x= np.array(x)
    return np.where(
        x>=0,
        1/(1+np.exp(-x)),
        np.exp(x) / (1+np.exp(x))
        )
def sigmoid_derivative(x):
    x= np.array(x)
    return x*(1-x)



def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-np.max(x, axis=1,keepdims=True))
    B = np.sum(A, axis=1, keepdims=True)
    return A/B

