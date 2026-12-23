import numpy as np 

# np.sqrt(x)     ctrl+k and ctrl+c for comment
# np.log2(x)
# np.log(x) ln(x) actually
# np.cos(x)
# np.pi
# np.sqrt([25,36,49]) is possible if you use numpy math functions    

#np.mean() of an array 
#np.std() 


#you can change the seed of this rng and you can create a new rng with a different seed
rng_1 = np.random.default_rng(3)


#rng = np.random.default_rng()
#x = rng.uniform(a, b)              # Tek sayı
#arr = rng.uniform(a, b, size=(2, 3))

W_0 = np.zeros((784,300))
W_1 = np.zeros((300,100))
W_2 = np.zeros((100,10))
weights = [W_0,W_1,W_2]
number_of_layers = 3
layer_shapes = np.array([[784,300],[300,100],[100,10]])  #number of input and output neurons 



rng = np.random.default_rng()
print(type(rng))




def init_with_for_loop(number_of_layers,layer_shapes,weights)
    #1st solution 
    for k in range(number_of_layers):
        
        n_in  = layer_shapes[k,0]
        n_out = layer_shapes[k,1]
        std_dev = np.sqrt(2/(n_in + n_out))
        
        for i in range(0,n_in):
            for j in range(0,n_out):
                u1 = rng.uniform(0,1)
                u2 = rng.uniform(0,1)
                flag=True
                while(flag):
                    if(u2 == 0):           
                        u2 = rng.uniform(0,1)                
                    else:
                        z = np.sqrt(-2*np.log(u2)) * np.cos(2*(np.pi)*u1)
                        weights[k][i,j] = z * std_dev
                        flag = False
                    
        print("mean= ", np.mean(weights[k]))
        print("std_dev= ", np.std(weights[k]))
    
    
def init_with_vectorization(number_of_layers,layer_shapes,weights):    
    #2nd solution 
    for k in range(number_of_layers):
        std_dev  = np.sqrt(2/(layer_shapes[k,0]+layer_shapes[k,1]))
        u1 = rng.uniform(0,1,size=(layer_shapes[k,0],layer_shapes[k,1]))
        u2 = rng.uniform(0,1,size=(layer_shapes[k,0],layer_shapes[k,1]))
        weights[k] = np.sqrt(-2 * np.log(u2)) * np.cos(u1) * std_dev
        

        
        
        
    
            
            
            
            
        
        
        





