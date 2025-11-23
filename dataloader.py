import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(0)

# Hyperparameters
image_size = 32
batch_size = 64 #--> what batchsize? experiment with 128. Can leave it 

transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def get_data_loader(data_dir='./data', batch_size=batch_size, train=True): 
    dataset = torchvision.datasets.CIFAR10(root=data_dir, train=train, download=True, transform=transform)
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=train)
    return loader


train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = get_data_loader(train=True, batch_size=batch_size)

test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = get_data_loader(train=False, batch_size=batch_size)




