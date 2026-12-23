import torch
from torch import nn

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in zip((3,32,64,128),(32,64,128,256)):
            layers += [nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.MaxPool2d(2)]
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    def forward(self,x):
        return self.head(self.features(x))

def make_model(name, pretrained=False):
    if name=='custom': return CustomCNN()
    if name=='mobilenet':
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,3)
        return model
    raise ValueError(name)
