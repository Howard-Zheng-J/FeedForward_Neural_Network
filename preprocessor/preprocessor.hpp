#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <utility>
#include <random>
#include <math.h>

void preprocess_iris_banknote(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size);

 void preprocess_dry_bean(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size);


void preprocess_letter(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size);

void preprocess_telescope_poker(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size);

void preprocess_segmentation(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size);

void preprocess_optical( std::vector<std::vector<float>>& training_inputs, 
std::vector<std::vector<float>>& training_targets,std::vector<std::vector<float>>& testing_inputs, std::vector<std::vector<float>>& testing_targets,
const std::string filename,int& input_size, int& output_size);

void preprocess_Page_Blocks( std::vector<std::vector<float>>& training_inputs, 
std::vector<std::vector<float>>& training_targets,std::vector<std::vector<float>>& testing_inputs, std::vector<std::vector<float>>& testing_targets,
const std::string filename,int& input_size, int& output_size);

void preprocess_sepsis( std::vector<std::vector<float>>& training_inputs, 
std::vector<std::vector<float>>& training_targets,std::vector<std::vector<float>>& testing_inputs, std::vector<std::vector<float>>& testing_targets,
const std::string filename,int& input_size, int& output_size);
