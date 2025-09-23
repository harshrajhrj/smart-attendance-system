import torch.nn as nn
import torch.functional as F
from collections import OrderedDict

class FaceRecognizer(nn.Module):
    def __init__(self, input_size=3, num_classes=65):
        super(FaceRecognizer, self).__init__()
        self.cnn = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(input_size, 32, kernel_size=3, stride=1, padding=1)),
            # ("norm1", nn.BatchNorm2d(32)),
            ("relu1", nn.ReLU()),
            ("pool1", nn.AvgPool2d(kernel_size=2, stride=2)),
            ("conv2", nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)),
            # ("norm2", nn.BatchNorm2d(64)),
            ("relu2", nn.ReLU()),
            ("pool2", nn.AvgPool2d(kernel_size=2, stride=2)),
            ("conv3", nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)),
            # ("norm3", nn.BatchNorm2d(128)),
            ("relu3", nn.ReLU()),
            ("pool3", nn.AvgPool2d(kernel_size=2, stride=2)),
            ("conv4", nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)),
            # ("norm4", nn.BatchNorm2d(128)),
            ("relu4", nn.ReLU()),
            ("pool4", nn.AvgPool2d(kernel_size=2, stride=2)),
            ("conv5", nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)),
            # ("norm5", nn.BatchNorm2d(64)),
            ("relu5", nn.ReLU()),
            ("pool5", nn.AvgPool2d(kernel_size=2, stride=2)),
        ]))
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)
        # self.softmax = nn.Softmax(dim=1)
        self.weight_init()

    def weight_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        self.fc2.bias.data.fill_(0)

    def forward(self, x):
        x = self.relu(self.cnn(x))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x
        # return self.softmax(x)





# Links
# 1. [Tutorial](https://www.youtube.com/watch?v=iBomaK2ARyI)
# 2. [Files](https://www.computervision.zone/lessons/code-and-files-26/)
