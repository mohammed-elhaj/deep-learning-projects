# Deep Learning Notebooks: CNNs, Vision and Sequence Models

My completed programming assignments from the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by DeepLearning.AI (Coursera), from the *Convolutional Neural Networks* and *Sequence Models* courses. Each folder is a notebook I implemented, with its helper code and data.

They show the fundamentals behind my later applied work: building networks layer by layer in NumPy, then with TensorFlow / Keras.

## Contents

| Folder | What I built | Key ideas |
|---|---|---|
| [Convolutional Neural Networks](Convolutional%20Neural%20Networks) | A CNN from scratch in NumPy (convolution, padding, pooling, forward and backward pass), then a Keras CNN for hand-sign classification | convolution maths, backpropagation through conv layers |
| [ResNets](ResNets) | ResNet-50 in Keras with identity and convolutional blocks | skip connections, very deep networks |
| [Transfer Learning with MobileNet](Transfer%20Learning%20with%20MobileNet) | A MobileNetV2-based classifier fine-tuned on a new dataset | transfer learning, data augmentation, fine-tuning |
| [face recognition](face%20recognition) | Face verification and recognition with a pre-trained FaceNet-style model | triplet loss, embeddings, one-shot recognition |
| [Neural style transfer](Neural%20style%20transfer) | Neural style transfer with a pre-trained VGG network | content and style cost, Gram matrices, optimising the image |
| [Name generator](Name%20generator) | A character-level RNN language model that generates dinosaur names, and Shakespeare-style text | RNN sampling, gradient clipping |

## Run a notebook

```bash
git clone https://github.com/mohammed-elhaj/deep-learning-projects.git
cd deep-learning-projects
pip install numpy tensorflow matplotlib h5py scipy pillow jupyter
jupyter notebook
```

Some folders keep zipped weights or datasets (for example `ResNet50.h5.zip`, `train_signs.h5.zip`); unzip them in place first. The notebooks were written for the course's TensorFlow 2 environment, so a few cells may need small changes on newer TensorFlow versions.

## Credit

The assignment structure, starter code, helper files and datasets belong to DeepLearning.AI. My work is the implemented functions and models inside each notebook.
