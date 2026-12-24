# FeedForward_Neural_Network
A configurable Feed Forward Neural Network built in C++ with backpropagation, sigmoidal activation, and benchmarking using 10 UCI Datasets. 


# Data Structure
The Neural Network itself is made out of several 2D vectors and a single 3D Vector. 
- **activations (2D Vector of Floats)**: The 2D Vector representing the outputs of each neuron of each layer. The first and last vectors represent the inputs from the dataset and the resulting output of the Neural Network based off the input.
- **biases (2D Vector of Floats)**: Represents the biases of each neuron of each layer, starting from the layer after the input layer to the output layer. As the input layer doesn't have any biases as it's supposed to represent the raw input, this causes this 2D vector to have 1 less layer than the actual number of layers.
- **errors (2D Vector of Floats)**: Represents the error of each neuron, the final vector represents how far the results are from the actual expected outputs. With each vector before it represents how much each neuron contributed to the error of the final result.
- **weights (3D Vector of Floats)**: Represents the connection between each layer indexed as weights[i][j][k]. i is the layer being transitions from, j is the layer receiving (i+1), and k is the current neuron from layer i. The number of layers similar to bias is actually layers-1 because the input layer do to similar reasoning. 


# Key Features
### Neural Network Creation and Training(`Neural_Network.cpp`):
- **Initialization (`init`)**: Creates the neural network based off the parameters given by the Topology (Vector of ints). Resizing all of the vectors as mentioned in the Data Structure section. The first and last integers of the vector Topology represents the number of neurons for the input and output layer respectively and every layer in between is a hidden layer. Biases, errors, and activations were initialized to 0, while the weights were numbers selected randomly from a range based off the topology between layers.
  - **Example**: For Topology {4,8,8,3}, this would create resize all the vectors above to represent a neural network with 4 neurons for input, 3 neurons for output, and 2 hidden layers that both have 8 neurons.
- **Training (`Train`)**: Trains the neural network after its creation using the data given by inputs (2D vector of floats). The number of loops its trained is based on max_epochs (int), where the current instance being used from inputs is forwarded through the neural network. The neural network is adjusted by backpropagation and this loops until either max_epochs is reached or the loss/error is below the threshold given.
  - **Forwarding (`forward`)**: Calculates the outputs of each neuron of a given layer using the inputs (outputs from the previous or the original inputs), weights, and biases which is then put through a sigmoidal function to introduce non-linearity and is the final output of the neuron.
  - **Back Propagation (`backpropagation`)**: Once the final output is calculated, the error (difference between the output and the expected) is taken. Once taken, the errors for all layers and their neurons preceding the output layer is calculated. The errors are then used to vary the weights and biases to hopefully gain more accurate results.

### Classification ('Neural_Network.cpp'):
- **Classification (`predict`)**: Classifies each instance of data using the trained neural network by giving the index of classification with the highest value.

### Preprocessor ('preprocessor.cpp'): 
Includes 10 dedicated preprocessors which encodes the classification of each output in one hot encoding, and splits the data for 70% training and 30% testing. 


# Project Structure


```text
.
├── Neural_Network/
│   ├── Neural_Network.cpp
│   └── Neural_Network.hpp
├── preprocessor/
│   ├── preprocessor.cpp
│   └── preprocessor.hpp
├── main.cpp
└── README.md

```

# How to run program
In main.cpp set the string filename into the filename of the dataset you're using from available datasets.
> **Example:** For the Dry Bean Dataset

```cpp
std::string filename = "Dry_Bean_Dataset.csv";
```
Then in main.cpp, change the preprocessor to being the corresponding one in Stage 1 (line 117)
> **Example:** For the Dry Bean Dataset

```cpp
 StageMetrics s1 =measureStage("Stage 1: Encoding/Preprocessing ",result,[&](){
        preprocess_dry_bean(training_data,training_target,testing_data,testing_target,filename,input,output);
    });
```
Then enter this compilation line into the terminal, of your IDE.
```bash
g++ main.cpp Neural_Network/Neural_Network.cpp preprocessor/preprocessor.cpp -o nn
```
Then run the executable
```bash
./nn
```
Once it's run, it will prompt you to enter in the parameters related to the neural network(# of neurons, # of epochs, etc.)
When the neural network is done classifying, the final summary page with the accuracy results, times, and memory usage are located in the text file Time&MemoryUsage.txt which is made by the program. 

> **Note:** Peak memory tracking in `main.cpp` uses `_msize` (`<malloc.h>`), which targets **Windows (MSVC or MinGW)**

