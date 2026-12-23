import numpy as np 
from glorot_initialization import init_with_vectorization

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
rng = np.random.default_rng()


#rng = np.random.default_rng()
#x = rng.uniform(a, b)              # Tek sayı
#arr = rng.uniform(a, b, size=(2, 3))


layer_shapes = np.array([[784,300],[300,100],[100,10]])  #number of input and output neurons 
weights = init_with_vectorization(layer_shapes,rng)










                    
     
    
    

        

        
        
        
    
            
            
            
            
        
        
        





