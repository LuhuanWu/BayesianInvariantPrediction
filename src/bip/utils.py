import sys
import os
import hashlib
import matplotlib.pyplot as plt
import numpy as np
from functools import partial
import torch
from collections import Counter
from itertools import combinations
from typing import Union, List

from torch.optim.lr_scheduler import _LRScheduler


class Logger(object):
    def __init__(self, fpath=None, mode='w'):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            self.file = open(fpath, mode)

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        #self.console.close()
        if self.file is not None:
            self.file.close()


class OptimizationCache:
    def __init__(self, max_size=5000, log_freq=False, strategy='lru'):
        self.cache = {}
        self.max_size = max_size
        if strategy == 'lru':
            self.eviction_strategy = self.lru
        elif strategy == 'lfu':
            self.eviction_strategy = self.lfu
            log_freq = True
        self.log_freq = log_freq
        if self.log_freq:
            self.frequency = {}
        

    def get_hash(self, z):
        return hashlib.sha256(str(z).encode()).hexdigest()
    
    def __len__(self):
        return len(self.cache)

    def add_to_cache(self, z, result):
        if len(self.cache) >= self.max_size:
            self.eviction_strategy()

        z_hash = self.get_hash(z)
        self.cache[z_hash] = result
        if self.log_freq:
            self.frequency[z_hash] = 1

    def get_from_cache(self, z):
        z_hash = self.get_hash(z)
        val = self.cache.get(z_hash, None)
        if self.log_freq and val:
            self.frequency[z_hash] += 1
      
        return val
    
    def lru(self):
        # least recently used
        self.cache.pop(next(iter(self.cache)))
    
    def lfu(self):
        # least frequently used
        least_frequent_key = min(self.frequency, key=self.frequency.get)
        self.cache.pop(least_frequent_key)
        self.frequency.pop(least_frequent_key)  


def determine_figure_size(_p):
    y_size = 2
    if _p > 10:
        return _p / 2, y_size
    if _p > 50:
        return _p/10 + 20, y_size
    else:
        return 5, y_size
    
    
def get_hash(z):
    return hashlib.sha256(str(z).encode()).hexdigest()


def plot_beta(beta, global_coeff, local_coeffs, 
              save_dir=None, _z_save_name=None, show_legend=False, title=True,
              save_format='png', xlabel="Covariate index"):
    p = local_coeffs[0].shape[0]
    #p = beta.shape[0]
    E = len(local_coeffs)
    beta_figure_size = determine_figure_size(p)
    plt.figure(figsize=beta_figure_size)
    
    
    covariate_indices = np.arange(1,p+1)
    if beta is not None:
        plt.plot(covariate_indices, beta, '--', label='true', color='red')
    
    plt.plot(covariate_indices, global_coeff, '-o', label='global', color='black')
    
    for e in range(E):
        plt.plot(covariate_indices, local_coeffs[e], 'o', label=f'env{e+1}', markersize=2)
    if title is not None:
        plt.title(title, fontsize=15)
    if show_legend:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=20)
    
    plt.xlabel(xlabel, fontsize=15)
    plt.ylabel(r"$\beta$", fontsize=15)
    
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(os.path.join(save_dir, f"beta_{_z_save_name}.{save_format}"), bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        
        
def plot_z(z_true, z_learned, title=None, save_dir=None, _z_save_name=None):
    p = z_true.shape[0]
    covariate_indices = np.arange(1,p+1)
    
    beta_figure_size = determine_figure_size(p)

    plt.figure(figsize=beta_figure_size)
        
    plt.scatter(covariate_indices[z_true==1], np.zeros(p)[z_true==1], color='red', marker='*', s=25, label='true')
    plt.scatter(covariate_indices[z_learned==1], np.ones(p)[z_learned==1], color='black', marker='o', s=25, label='learned')
    
    plt.xlabel("Covariate index", fontsize=15)
    plt.ylabel(r"Active $z$", fontsize=15)
    
    
    if title is not None:
        plt.title(title, fontsize=15)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=15)
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(os.path.join(save_dir, f"z_{_z_save_name}.png"), bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        

def plot_sigma(sigma, fig_save_dir, save_name, xlabel='Covariate index', title=False):
    p = sigma.shape[0]
    
    figure_size = determine_figure_size(p)

    plt.figure(figsize=figure_size)
    
    plt.axhline(0.5, linestyle='--', c='grey')
    plt.plot(np.arange(1, p+1), sigma, 'o')
    plt.ylim(0,1)
    if title is not None:
        plt.title(title, fontsize=15)
    plt.tight_layout()
    plt.xticks(np.arange(1, sigma.shape[0]+1))
    plt.xlabel(xlabel, fontsize=15)
    plt.ylabel(r"$q(z)$", fontsize=15)
    if fig_save_dir is not None:
        plt.savefig(os.path.join(fig_save_dir, save_name), bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        
        
def plot_env_coeffs(env_coeffs, p1, save_dir=None, title=True, save_format='png', xlabel="Covariate index"):
    E, p2 = env_coeffs.shape
    p = p1 + p2
    beta_figure_size = determine_figure_size(p)
    plt.figure(figsize=beta_figure_size)
    
    
    covariate_indices = np.arange(1+p1,1+p)
    for e in range(E):
        plt.plot(covariate_indices, env_coeffs[e], 'o')
    plt.xlabel(xlabel, fontsize=15)
    
    if title:
        plt.title(f"environment coeffs", fontsize=15)
        
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(os.path.join(save_dir, f"env_coeffs.{save_format}"), bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def binary_tensor_to_int(binary_tensor):
    # Length of the binary tensor
    p = binary_tensor.shape[-1]

    powers_of_2 = torch.pow(2, torch.arange(p))

    # Dot product of binary tensor with powers of 2
    return torch.sum(binary_tensor * powers_of_2, dim=-1).int()


def int_to_binary_tensor(int_values, p):
    powers_of_2 = torch.pow(2, torch.arange(p))

    # Dot product of binary tensor with powers of 2
    return (int_values.unsqueeze(-1) & powers_of_2).bool().int()



def precompute_tensor(X: torch.Tensor, y:torch.Tensor):
    # X: (..., n, p), y: (..., n)
    assert (len(X.shape) == len(y.shape) + 1) and  (X.shape[:-1] == y.shape), f"X.shape: {X.shape}, y.shape: {y.shape}"
    y = y.unsqueeze(-1)  # (..., n, 1)
    XtX = X.transpose(-1, -2) @ X # (..., p, n) @ (..., n, p) -> (..., p, p)
    Xty = (X.transpose(-1, -2) @ y).squeeze(-1) # (..., p, n) @ (..., n, 1) -> (..., p, 1) -> (..., p)
    return XtX, Xty


def precompute_list(X: List[torch.Tensor], y:List[torch.Tensor]):
    # X: a length-E list of tensors where each tensor is of shape (N_e, p)
    # y: a length-E list of tensors where each tensor is of shape (N_e,)
        
    XtX = []
    Xty = []
    for Xe, ye in zip(X, y):
        XtX_e, Xty_e = precompute_tensor(Xe, ye)
        XtX.append(XtX_e)
        Xty.append(Xty_e)
        
    XtX = torch.stack(XtX, dim=0) # (E, p, p)
    Xty = torch.stack(Xty, dim=0) # (E, p)
    return XtX, Xty
    

@torch.jit.script
def precompute(X:Union[torch.Tensor, List[torch.Tensor]], 
               y:Union[torch.Tensor, List[torch.Tensor]]):
    if isinstance(X, torch.Tensor) and isinstance(y, torch.Tensor):
        return precompute_tensor(X, y)
    elif isinstance(X, List[torch.Tensor]) and isinstance(y, List[torch.Tensor]):
        return precompute_list(X, y)
    raise NotImplementedError()
        

def get_ols(X=None, y=None, XtX=None, Xty=None, epsilon=torch.tensor(0.0)):
    if XtX is None and Xty is None:
        XtX, Xty = precompute(X, y)
    return get_ols_precompute(XtX, Xty, epsilon)



def get_ols_precompute(XtX, Xty, epsilon=torch.tensor(0.0)):
    # XtX: (..., p, p) Xty: (..., p)
    assert (len(XtX.shape) == len(Xty.shape) + 1) and (XtX.shape[:-1] == Xty.shape), f"XtX.shape: {XtX.shape}, Xty.shape: {Xty.shape}"
    return torch.linalg.solve(XtX + epsilon*torch.eye(XtX.shape[-1], device=XtX.device), Xty)
    

def sigmoid(phi, use_numpy=False):
    if use_numpy:
        return 1./(1+np.exp(-phi))
    return 1./(1+torch.exp(-phi))


def logit(sigma, use_numpy=True):
    if use_numpy:
        return np.log(sigma) - np.log(1-sigma)
    return torch.log(sigma) - torch.log(1-sigma)


def unique_tensors_sorted_by_frequency(tensor_list):
    # Convert each tensor to a tuple for hashing
    tensor_tuples = [tuple(tensor.tolist()) for tensor in tensor_list]

    # Count the frequency of each unique tensor
    frequency = Counter(tensor_tuples)

    # Sort by frequency (most common first)
    sorted_tuples = frequency.most_common()

    # Convert tuples back to tensors
    sorted_tensors = torch.stack([torch.tensor(tensor) for tensor, _ in sorted_tuples], dim=0)
    frequencies = [freq for _, freq in sorted_tuples]

    return sorted_tensors, frequencies


# data generating utils
def uniform(min,max, size=()):
    assert max>=min, f"max: {max}, min: {min}"
    return np.random.rand(*size) * (max-min) + min


def random_sign(size=()):
    return np.random.choice([-1,1], size=size)


def uniform_with_random_sign(min, max, size=()):
    return uniform(min, max, size=size) * random_sign(size=size)


def uniform_with_random_sign_and_act(min, max, act_prob, size=()):
    assert 0<=act_prob<=1, act_prob
    act_prob = np.random.binomial(1,act_prob, size=size)
    val = uniform_with_random_sign(min, max, size=size)
    return val * act_prob


def get_all_zs(p, p_max=None):
    if p_max is None:
        p_max = p
    elements = np.arange(p)
    all_zs = []
    for k in np.arange(0, p_max+1):
        # Generate all combinations of k elements from the array
        combinations_list = np.array(list(combinations(elements, k)))
        for combination in combinations_list:
            _z = torch.zeros(p)
            _z[combination] = 1  
            all_zs.append(_z)
    all_zs = torch.stack(all_zs, dim=0) 
    return all_zs

