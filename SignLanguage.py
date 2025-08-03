import torch.nn as nn
class Sign_language(nn.Module):
    def __init__(self):
        super(Sign_language , self).__init__()
        self.cf1 = nn.Linear(28*28 , 128)
        self.cf2 = nn.Linear(128 , 64)
        self.cf3 = nn.Linear(64 , 10)
        self.relu = nn.ReLU()
        
    def forward(self , x): 
        x = x.view(-1 , 28*28)
        x = self.relu(self.cf1(x))
        x = self.relu(self.cf2(x))
        x = self.cf3(x)
        return x
