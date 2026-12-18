#newshape_input =  rng.standard_normal((100,30))100sample rows , 30 number feature cols 
# newshape_input =  rng.standard_normal((100,30))
# z = xw+b
# in matmul we use (100*30) * (30*20) 
# Variable	Expected shape
# X	(100, 30)
# W	(30, 20)
# Z	(100, 20)
# A	(100, 20)
import numpy as np 
def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-np.max(x, axis=1,keepdims=True))
    B = np.sum(A, axis=1, keepdims=True)
    return A/B


def CCEntropy( Predicted , Target):
    save = np.clip(Predicted, 0.0000001, 1)
    loss = Target * np.log(save)
    loss = -1 * (np.sum(loss, axis=1))      
    loss =  np.mean(loss)
    return loss
p = [[1.0, 0.0],
     [0.0, 1.0]]

t = [[0, 1],
     [1, 0]]
CCEntropy(p, t)
#fact : 
# while preparing the predicted input array [[0.9, 0.1],[0.7, 0.3],[0.8, 0.2]] target : [[1,0],[1,0],[1,0]]
#the predicted input shape is (3,3) so we apply a multiplication for target with P 
# result this 1	[0.9, 0]	0.9 |  [0.8, 0] 0.8  | [0.7, 0]	0.7
#afer sum we get 0.9 0.7 0.8
#this is loss = Target * np.log(Predicted)

### 100 SAMPLE 2 CLASSES
# in our case we have 100 sample with 2 classes M and B 
#2 possibe predicted classes , 
# A real target telling us which class is correct
# #
# Sample	Predicted B	Predicted M	Target
# 1	          0.9              0.1     [1, 0]
# 2	          0.3	          0.7	     [0, 1]
# 3	          0.8       	0.2       [1, 0]

# our loss formula contain the - product of target and log(predicted)
# for example the prediction is [0.9  , 0.1] , and the target is [1,0]
# the loss is == [1,0]*[log(0.9), log(0.1)]
# #result [log(0.9),0] 
##is not end yet , its just the first sample 
     #   | -0.105  0|
     #   | 0  -0.357|
#LOSS =  |-0.223   0|

# we use np.sum(loss, axis=1) numpy adds values horizontally across the columns 
##
     #   | -0.105 +  0|
     #   | 0  + -0.357|
#LOSS =  |-0.223 +   0|

# p = np.array([[0.9,0.1],[0.8,0.8]])
# t = [[1,0],[0,1]]
# print(CCEntropy(p,t)) == 0.1642 == > explain the average cce loss for 2 sample 
## means the model average loss across those sample is ~0.1643

# rngit ag = np.random.default_rng(seed=42A
#softmax ::
# mash =  rng.standard_normal((100,2))
# S = softmax(mash)
# print(S.shape)
# s = np.sum(S, axis=1)
# print(s)



# Xtrain(455,23)->L0->L1->L2->softmax->CCE

# after using the dataset input features and use the hidden layer and setting softmax as the final layer
#now we need to test cce to get the loss and correct the weight afterward 
#  here we use the A as predicted input , rememeber that A is the sigmoid output of the last hidden layer
# then we use y_train as Target inside the CCE , 
##first remarque Target shape (445,) doesnt fit the cce function , so we use np.eye(2)[oldtarget]
# we get (445,2) , were good now , to calculate the loss , booom loss ==0.6956292393708954 
#here the loss tells us how wrong the model prediction are , then we use gredient to determine 
#how to adjust the weights to reduce that loss Wnew =  Wold - (LR*Gredient) 
### Biig But | we need to get the average loss for all the samples, so we use 
##* W_new =  W_old -  lr * Gredient
#  bit not any gredient we use the Batch Gradient Descent for all samples
## * Explanation Batch GD looks all the 455 samples, average the error then take one step
##* from gradient to Dw2  nothing changed , its just the name
###*
####################*Layer    weights        gredient
####################*Layer0      W0            dw0
####################*Layer1      W1            dw1
####################*Layer2      W2            dw2
##* Gredient is so vague so we needed to say which Layer's gredient
##*So dw2 is the gredient that belongs to w2 same goes for Dw1 --> W2
##*** Dw2 means "d" the change/slop of the LOSS "w2" with respect to the weights Layer2
##dw2 is table of numbers , one number per weights in w2 and each number says
##*- big positive number -->this weights is pushing the error up , so decrease it a lot
###* small number near 0--> this weights barely matters , leave it alone
###* Negative number --> this weights should go up

##########* back to the batch gredient descent #############
########* the dw2 address to the number of samples (445) 
##########* its the average  advice of all 445 samples combined 

###*dW2 = A1ᵀ @ dZ2 
###*dZ2 = (A2 - Y) / 455 
###################*dZ2 = (A2 - Y) / 455#############3
###*how wrong the model was in each sample output
#* A2:what the model predicted [0.7,0.8]
#* Y: what was  true [1,0]
#*A2 -Y =  the mistake [0.7 - 1, 0.3 - 0] = [-0.3, +0.3]
###* we read class 0 should go uo by 0.3 , class 1 should go down by 0.3
###*dW2 = A1ᵀ @ (A2 - Y) / 455 total of sample "average mistake"
####* we use A1 to connect the value from  one neurons in the layer 1 to the neuron int he layer 2
#####* so to calculate the weights contibuted to the error we need :
########*the input it receive A1
##*@  And
########* the error at its destination Dz2 === (A2 - Y) / 455 
######*So dZ2 = the average mistake of the output layer. Shape: (455, 2), one row per sample.
########* We hand out blame to each weight depending on how active its input was (A1ᵀ @)
#####*The result dW2 is the advice used in W2 = W2 - lr * dW2.
#  
## the formula here 
##W_new =  W_old - lr * dw2
###* Explanation 
## big things happend , well first 
## W_new =  W_old - lr * (A2) its not the easy  we have a lot of things to add 
##Wnew2 =  W2old - Lr *Dw2 
## Dw2 === weight gradient 
###############A1 is the layer before activation softmax
################CCE must recieve A2 , the softmax prediction(455,2)
###############
## but this shit shit not over yet , after mulitple line of mathematicall experssions
## we get Dw2 = Atranpose @ Dz2
# and Dz2 =  A2 -Traget /NUMBER OF SAMPLE 455
# THE COMPLETE process is  
# Calculate dZ2. ##Output error
# Calculate dW2. ##Weight gradient
# Calculate bias gradient db2
# 1. Update W2new  ## Update weights
# 2.update the bias b2new
# and no extra decision by 455 when calculating Dw2
# and same thing for the bias B2new  =  B2old -Lr *db2




#*BD2  db2 is the derivative (gradient) of the loss with respect to the bias
#*how much the loss changes if the bias changes a little.
#* blame = input × mistake

#** For a normal weight: blame = A1 × dz2
#** For the bias: the input is 1, so blame = 1 × dz2 = dz
#thats why 2 appears in db2
##**payy attention!!
# we have blame = input*mistake
### for a normal  weight blam  =  A1 *Dz2 , A1 is the predicted values

# The formula for dW2
# dW2 = A1ᵀ @ dZ2

# where
# dZ2 = (A2 - Y) / 455

# Put together in one line:
# dW2 = A1ᵀ @ (A2 - Y) / 455
# What each piece is
# Symbol	Meaning	Shape
# A1	output of the previous layer (the input to layer 2)	(455, n)
# A1ᵀ	A1 transposed	(n, 455)
# A2	softmax predictions	(455, 2)
# Y	true labels, one-hot (np.eye(2)[y_train])	(455, 2)
# 455	number of samples, this is the "batch average"	
# dW2	result, same shape as W2	(n, 2)



#we use np,eye(2) to convert the label into one-hot encoding
# 0 = Bening | 1 =Malignant
# y_train = [0, 1, 1, 0] == Target =    [
                                        # [1, 0],
                                        # [0, 1],
                                        # [0, 1],
                                        # [1, 0]
                                        # ]
#because the output layer has two neurons and uses softmax produce prob per sample
## we convert y_train into ""onehot"" encoded traget
           # [0.8 0.2]
# A[-1] =    [0.3 0.7]
#            [0.6 0.4]
#            [0.9 0.1]  
#we need to compare these (A) Prediction with correct answers (target)
# to caculate the output later error
# we get the numbe rof samples N =32 len(y_train)
# we use it to caculate the average gradient accros the batch 
# once for all 
### Dz: gredient of the loss with respect to Z ==  mesure how the error changes with the layer's weighted sum
### Dw: Gradient of the loss with respect to weights	=== Tells us how to adjust weights
# db == 	Gradient of the loss with respect to biases	Tells us how to adjust biases
# i -=1  ===> i = 3-1 =2

# if i == len(self.network)-1:  # output layer
####  dz[i] = (A[i] - Target) / N
# first we use A[i] the values of the output layer then we go in descending order
#dz referes to how much the value of loss changes in respect of the weighted sum Z changes 
# Dz= (A[i] - Target)/N  ==> is the error seperated on all the samples
#####                                                                 #########
####Dz[i] = dz[i+1] @ self.network[i+1]._weights.T * sigmoid_derivative(A[i])##
#####                                                                 #########
#unlike output layer , we dont have a direct comparaison between its activation and the correct target
## the A[i] in hidden layer holds detected features , not final predictions,and cant be compared to Target values
###A[i] contains values like radius =0.5 , perimtere =0.9 while A[-1] has [1,1,0,1,0,1]
# in Dz hidden layer we use Dz[i] for the output layer in dz[i+1]
#also we use self.network._weights fromt he output layer  too 
# and we multply the value by the derivative sigmoid of A[i] of the output layer
#we use derviative to undo the sigmoid activation A[i] = sigmoid(Z[i]) and mesure how sensitive the neurons 
# was at that moment  
# remember in forward A[i]= sigmoid(Z[i])





####
# after the forwad prop we get the output A[-1] with sigmoid-softmax applied 
#  it represent the final prediction
#  then we use A[-1] target devided on number of samples to get the error  seperated on all the sample
#  we call it dz represent the change of the error in respect of the change of the layer's weighed sum
#  after getting the dz we use this value in calculation the dz for the hidden layer ,
#  we use   dz[i+1] from the output layer and we use the weights from the output layer too
# dz[i+1] @ _weights.T  ,
#  the products represent the dA[i] which is the error of the activated output A[i]
# the output is dA[i] , then multiplying by sigmoid_derivative(A[i]) , is the exact step undo the 
#the sigmoid and turn dA[i]  to dz[i]
# then we multiply with derivationof sigmoid A to undo the sigmoid layer and get the error  
# 
#after dz calculation which the raw blame distributed on weighted 
# 

##########################################DZ########################################3
# Multiplying dz[i+1] by weights.T means collecting all the blame sent back from every next-layer neuron you connected to,
#  based on how loudly you talked to each one.
# Imagine you are a neuron in layer i. You shouted your answer forward to 2 bosses in layer i+1:
# • You yelled at Boss A with a megaphone (weight = 10).
# • You whispered to Boss B (weight = 1).
# Later, both bosses get into trouble (dz[i+1]):
# • Boss A gets a blame of 5.
# • Boss B gets a blame of 2.
# When you do dz[i+1] @ weights.T, you simply add up your share of both bosses' trouble:
# • From Boss A: 5 (blame) × 10 (megaphone) = 50
# • From Boss B: 2 (blame) × 1 (whisper) = 2
# • Your total blame (dz[i]): 50 + 2 = 52
#* then we multiply with derivation to undo the sgmoid layer activation and make it row


##### to recap backprop
# in fit function first thing we do is forward prop in this function we are supposed to 
# calculate the weighted sum of the inputfeatures and the random generated weights
# and then calculate the A which the sigmoid activation function the applies the non linearity aspect on 
# the weighted sum ,because without an sigmoid activation, we will get a linear relationship between all features
# while the relation between feature are non linear , our dataset output is a classification M and B 
# means the expected output wil be a sectors not a regression line , means the weighted sum should be bends 
# between [0,1] as predictions so in the final output we result a preciton % for M and B 
# the forward prop should result : Z raw blame of the weighte sum and A which is the activated weighte sum has value [1,0]

# then we move to the next part of our fit program . The backprop 
# the forwad prop gives the A and which is the most important value in this function
# the backprop start with the output layer value and start going backward using A[i+1] and A[i-1]
# in  a reversed loop using L hidden-layers as a itirator , Now our main goal is to find the new updated Weights
# using this function  ##  dw[i] = x_train.T @ dz[i] ## so first we need to find Dz which is the raw blame or the error distribued on all the samples
# we get the blame value by calculation the difference between the final hidden layer preduction and the valid target result
# then we divid on the number of batch samples , then we get the value of Dz for the last hidden layer before the output layer result
# , then we use the same method for the upper layer n-1 , but in this case we gonna use dz[i+1]  as the blame that we gonna distribute
# on all the netword weights , like a megaphone that will magnifiy the error rate through all the weights though all the layer
# then we multiply by derivative of sigmoid 
# to undo the activation layer Added by A[i] and keep the dz as the raw blame.  

