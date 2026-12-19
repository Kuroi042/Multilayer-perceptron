import numpy as np 
 
def sigmoid(x):
    x= np.array(x)
    return np.where(
        x>=0,
        1/(1+np.exp(-x)),
        np.exp(x) / (1+np.exp(x))
        )
# def sigmoid(x):
#     return 0.5 * (1 + np.tanh(x / 2))

x= np.array([-2, 0, 2])

# def sigmoid_derivative(A):
#     return A * (1 - A)
def sigmoid_derivative(x):
    x= np.array(x)
    return x*(1-x)



def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-np.max(x, axis=1,keepdims=True))
    B = np.sum(A, axis=1, keepdims=True)
    return A/B


# z= [2.0,0.0] , apply sigmoid on z 
# for 2.0 = 0.881 for 0.0 =0.5 | 0.8+0.5 >1
# part 2 softmax on A = [0.881, 0.500]
# get the max value 0.8
# [0.8-0.8 , 0.5-0.8] = [0,-0.3 ]
# exp(0) = 1 exp(-0.3) = 0.6 , sum = 1.6 
#* sum/b = (exp(1)-exp(0.6))/sum
#  1./1.6 = 0.59 (59.4%)
#  0.683 / 1.683  (0.406)



# print(p.shape)