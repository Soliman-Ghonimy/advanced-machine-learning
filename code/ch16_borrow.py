import io
import zipfile
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision.models import resnet18

# 200 pictures of walls without and 200 with a crack
z = zipfile.ZipFile("crack_sample.zip")
names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
X = np.stack([np.array(Image.open(io.BytesIO(z.read(n))))
              for n in names]) / 255
y = np.array([n.startswith("positive") for n in names])

# scale with the numbers of ImageNet, not with our own
X = (X - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
X = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2)

net = resnet18(weights="IMAGENET1K_V1")   # 47 MB, once
net.fc = torch.nn.Identity()              # remove the last layer
net.eval()                                # freeze the running means
with torch.no_grad():
    features = net(X).numpy()             # 512 numbers a picture
print("features:", features.shape)

order = np.random.default_rng(0).permutation(200)
test = np.r_[order[100:], 200 + order[100:]]
for n in (2, 5, 20, 100):
    train = np.r_[order[:n], 200 + order[:n]]
    model = LogisticRegression(C=0.1, max_iter=1000)
    model.fit(features[train], y[train])
    wrong = model.predict(features[test]) != y[test]
    print("%3d pictures of each kind: error %.3f, missed cracks %d"
          % (n, wrong.mean(), wrong[100:].sum()))
