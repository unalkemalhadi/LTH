import numpy as np 

def feed_forward(weights,bias,X):   #X is the data 
    z = weights(i) @ X + weights(len(weights)-1)
    for i in range(len(weights)-1):
        z = np.maximum(0,z)
        z = weights(i) @ z + weights(len(weights)-1)
        
    #return softmax(z)
        
    