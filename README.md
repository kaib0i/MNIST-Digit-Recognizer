# MNIST-Digit-Recognizer
## Code generated with assistance of ChatGPT. Framework/idea/general knowledge from 3Brown1Blue on Youtube.
## Website drawing interface and visualization made by Chatgpt

This is a digit recognition neural net built using numpy. It was trained on the MNIST handwritten digit database using 60K images for training and 10k for testing. 

## Training versions
- The first iteration trained using stochastic gradient descent on a sample of 1,000 images, reaching an accuracy of 63.5%
- The second trained again using SGD but on the whole 60k training set, reaching a 96.83% accuracy
- The final model used the same framework as the previous but with vectorized functions to allow batch training of 32 images per batch, reaching 97.5% accuracy

Final model's main purpose was to optimize how many updates occured opposed to increasing model accuracy. Minor increase in accuracy likely came from additional epochs.

## Architecture
- Input layer: 784 neurons. Input is a 28x28 pixel black and white image, flattened to a 1x784 array with values ranging from 0 (black) to 255(white)
- Hidden layer: 64 neurons, sigmoid activation to prevent layer collapse
- Output layer: 10 neurons, softmax activation to get output values to total to 1 (percentages)
- Loss model: Cross entropy

## Repository contents
- Recognizer.ipynb: interactive graphical interface to try it out!
- Digit-rec.ipynd: Development notebook with annotations at each step
- mnist_model_vectorized.npz: final model weights/biases
- mnist_model.npz: pre-vectorization/batch method weights/biases


## Current issues
Model struggles to identify the number '7' despite high accuracy in testing. Most likely an issue with how the image is processed between drawing app and network input. 
UPDATE: Fixed! Network is EXTREMLEY sensitive to vertical centering. Previous method recentered drawing using outer boundaries of pixels which gave the network abnormal inputs from the 7's it was trained on. Switched to a center of mass calculation to determine center for resizing. 
