import numpy as np
from sigmoid import *


def cost_function_reg(theta, X, y, lmd):
    m = y.size

    # You need to return the following values correctly
    cost = 0
    grad = np.zeros(theta.shape)

    # ===================== Your Code Here =====================
    # Instructions : Compute the cost of a particular choice of theta
    #                You should set cost and grad correctly.
    
    #
    theta_reg = theta[1:]
    h = sigmoid(X@ theta)
    eps = 1e-15
    hclip = np.clip(h,eps,1-eps) 
    unregcost = - 1/m * (y @log(hclip) + (1-y)@ log(1-hclip))
    reg = (lmd/( 2*m))* (theta_reg@theta_reg) 
    cost = unregcost + reg 
    grad = 1/m *(X.T @(h-y))
    grad[1:] += (lmd /m) *theta_reg
                    
                    
                    


    # ===========================================================

    return cost, grad
