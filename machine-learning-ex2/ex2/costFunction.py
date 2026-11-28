import numpy as np
from sigmoid import *


def cost_function(theta, X, y):
    m = y.size

    # You need to return the following values correctly
    cost = 0
    grad = np.zeros(theta.shape)

    # ===================== Your Code Here =====================
    # Instructions : Compute the cost of a particular choice of theta
    #          You should set cost and grad correctly.
    
    #
    
    h = sigmoid(X@theta)
    eps = 1e-15
    hclip = np.clip(h,eps, 1 - eps ) 
    cost = - (1/m) *( y@np.log(hclip) + (1-y)@ np.log(1-hclip))
    grad = ( 1/m) * (X.T @ (h-y))
    


    # ===========================================================

    return cost, grad
