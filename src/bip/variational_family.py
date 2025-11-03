import torch
import torch.nn as nn
import numpy as np


from bip.utils import sigmoid


class MeanFieldPosterior(nn.Module):
    
    def __init__(self, phi):
        
        super(MeanFieldPosterior, self).__init__()
        self.phi = nn.Parameter(phi, requires_grad=False)
        self.p = phi.shape[0]

    
    @property
    def sigma(self):
        return sigmoid(self.phi, use_numpy=False)
    
    def sample(self, sample_shape=()):
        us = torch.rand(*sample_shape, self.p)
        
        zs = (us < self.sigma)  #boolean value

        return zs
    
    def q(self, zs):
        assert zs.shape[-1] == self.p, zs.shape
        sigma = self.sigma
        return torch.prod(zs*sigma + (1-zs)*(1-sigma), dim=-1)
    
    def grad_logq(self, zs):
        # grad_phi log q(z|\phi)
        sigma = self.sigma
        return zs * (1-sigma) - (1-zs) * sigma
    
    def logqoverp(self, zs):
        # assume p(z) is uniform
        zs = zs.float()
        sigma = self.sigma
        return (zs * torch.log(sigma) + (1-zs) * torch.log(1-sigma) - np.log(0.5)).sum(-1)
    
    def analytical_kl_and_grad(self,return_grad=True):
        # assuming a uniformative prior of z
        p = self.p
        sigma = self.sigma
       
        entropy = - (sigma*torch.log(sigma) + (1-sigma)*torch.log(1-sigma))
        assert entropy.shape == self.phi.shape, entropy.shape 
        
        kl = -entropy.sum() - p * np.log(0.5)
        if return_grad:
            kl_grad = (torch.log(sigma) - torch.log(1-sigma)) * sigma * (1-sigma)
        else:
            kl_grad = None
            
        kl = kl.detach()
        return kl, kl_grad

    def set_grad(self, grad):
        self.phi.grad = grad

    def update(self, delta):
        # update for gradient descent
        self.phi -= delta
        
    def l0_expected(self):
        # expected sum zs = sum sigma
        return self.sigma.sum()
    
    def l0_grad_expected(self):
        sigma = self.sigma
        l0_grad = sigma * (1-sigma)
        return l0_grad