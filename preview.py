# Preview the clean and triggered images from the MNIST dataset

import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from backdoor_fine_pruning import PoisonedMNIST, apply_trigger

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

data = datasets.MNIST("./data", train=True, download=False, transform=transform)

image, label = data[0]

print("Label:", label)
print("Tensor shape:", image.shape)
print("Tensor value range:",
      round(image.min().item(), 3),
      "to",
      round(image.max().item(), 3))

triggered = apply_trigger(image)
plt.subplot(1, 2, 1)
plt.imshow(image.squeeze(), cmap="gray")
plt.title("Clean")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(triggered.squeeze(), cmap="gray")
plt.title("Triggered")
plt.axis("off")

plt.show()