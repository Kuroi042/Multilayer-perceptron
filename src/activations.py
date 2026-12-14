import numpy as np 
 
# def sigmoid(x):
    # x= np.array(x)
    # return np.where(
    #     x>=0,
    #     1/(1+np.exp(-x)),
    #     np.exp(x) / (1+np.exp(x))
    #     )
def sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))

x= np.array([-2, 0, 2])

def sigmoid_derivative(A):
    return A * (1 - A)
# def sigmoid_derivative(x):
#     x= np.array(x)
#     return x*(1-x)

#softmax convet the last hidden network layer logis to probabilities
# imagine z[2,1] == [0.731,0.269]
# get the max
# get the max of each row and ubstract that value for each value in the array
# x =
# [[2, 1],      [[2],           
#  [3, 2],  ==== [3],
#  [1, 4]]      [4]]
#[[exp(0),  exp(-1)],
#  [exp(0),  exp(-1)], == subtract the max from each value then apply expo
#  [exp(-3), exp(0)]]
#A =                b=
# [[1.000, 0.368],  [[1.368],
#  [1.000, 0.368],  [1.368],
#  [0.050, 1.000]]  [1.050]]
# a/b
# [[0.731, 0.269],
#  [0.731, 0.269],
#  [0.047, 0.953]]

def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-np.max(x, axis=1,keepdims=True))
    B = np.sum(A, axis=1, keepdims=True)
    return A/B


A = [0.5,0.8,0.2]
# print(sigmoid_derivative(A))



# print(p.shape)