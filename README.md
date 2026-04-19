# MLP and CNN MNIST Classification Project

## Description

For this project, I implemented two models from scratch to classify handwritten digits from the MNIST dataset:

* a Multi-Layer Perceptron (MLP)
* a Convolutional Neural Network (CNN)

The goal was to manually implement how neural networks work, including forward propagation, backward propagation, activation functions, and loss.

---

## What was implemented

### MLP

* 2-layer neural network
* Sigmoid activation for the first layer
* Softmax for the output layer
* Cross-entropy loss
* Manual gradient descent
* Batch training

### CNN

* One convolutional layer (no padding)
* ReLU activation
* Fully connected output layer
* Softmax + cross-entropy
* Backpropagation for both convolution and fully connected layers

---

## Results

* MLP Test Accuracy: 0.9541
* CNN Test Accuracy: 0.9030

---

## Note about CNN runtime

The original CNN version used nested loops for convolution and gradient calculations, which made it extremely slow on the full MNIST dataset.

To make it run in a reasonable time, I changed those parts to use NumPy vectorized operations. The logic is still the same and no deep learning libraries were used for the model itself.

---

## Files in the project

* `mlp_template.py` → MLP implementation
* `cnn_templates.py` → CNN implementation
* `mlp_cnn_mnist.py` → main file (training + testing)
* `read_mnist.py` → loads the dataset
* `model_utils.py` → helper functions
* `requirements.txt` → dependencies
* `saved_models/` → stores trained model files

---

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python mlp_cnn_mnist.py
```

---

## Notes

* No prebuilt neural network layers were used (like torch.nn or keras)
* Everything was implemented manually using NumPy
* The project follows the structure and requirements given in the assignment

---

## Author

Jeremie Victorious
