#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <unordered_map>
#include <utility>
#include <random>
#include <math.h>

void forward(
const std::vector<float>& inputs,const std:: vector<float>& biases, 
std::vector<std::vector<float>>& weights, std::vector<float>& activation);

void backpropagation
(const std:: vector<std::vector<float>>& activation,
 const std:: vector<float>& inputs,
 const std:: vector<float>& targets,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases,std:: vector<std::vector<float>>& errors,
 float learning_rate
);



void train
(const std::vector<std::vector<float>>& inputs,
 const std::vector<std::vector<float>>& targets, 
 std::vector<std::vector<float>>& activations,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases, std:: vector<std::vector<float>>& errors,
 float learning_rate,int max_epochs, float error_threshold);

void init
(
 std::vector<std::vector<float>>& activations,
 std:: vector<std::vector<float>>& errors,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases,
 std::vector<int>& topology);

int predict
(const std::vector<float>& inputs,
 std::vector<std::vector<float>>& activations,
 std::vector<std::vector<std::vector<float>>>& weights,
 const std:: vector<std::vector<float>>& biases);

void validation();
