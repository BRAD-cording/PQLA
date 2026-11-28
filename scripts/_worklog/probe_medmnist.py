import medmnist

print("version:", medmnist.__version__)
names = [n for n in dir(medmnist) if n.endswith("MNIST")]
print("classes:", names)
