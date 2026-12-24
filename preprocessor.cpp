#include "preprocessor.hpp"
#include <sstream>
#include <unordered_map>

void preprocess_iris_banknote(          //i will mainly explain only 1 preprocessor as the rest follow a similar format
    std::vector<std::vector<float>>& training_inputs, std::vector<std::vector<float>>& training_targets, 
    std::vector<std::vector<float>>& testing_inputs,std::vector<std::vector<float>>& testing_targets, 
    const std::string filename,int& input_size, int& output_size) {

    std::ifstream file(filename);

    if(!file.is_open()){            //checks if file exists
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }

    std::string line;                       //string for line
    std::vector<std::vector<float>> raw_inputs;     //vector representing the full input in a 2d vector
    std::vector<int> raw_ids;                       //vector for all the number of classifications, listed as ids
    std::unordered_map<std::string, int> label_to_id;       //unordered map to keep track of all unique classificatiom

    int index = 0;
    while (std::getline(file, line)) {          //look through the file
        if (line.empty()) continue;             //if the line is empty skip it

        int current = 0;                    //this is to keep track of if you get to the target or it's still on a feature
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});           //push back an empty vector to raw inputs

        while (std::getline(stream, cell, ',')) {       //break down the line into individual strings
            if (current < 4) {          //curr < 4
                raw_inputs[index].push_back(std::stof(cell));       //push the feature value in raw_inputs[index]
            } 
            else {          //if curr > 4 you reached the target
                if (label_to_id.find(cell) == label_to_id.end()) {      //check if this target classification has been discovered
                    label_to_id[cell] = label_to_id.size();             
                    //if so it will be labeled as the number it was discovered, meaning if it was the second one discovered it would be output neuron 2
                }
                raw_ids.push_back(label_to_id[cell]);           //push the new number classification into raw_ids
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;         //if the inputs somehow empty stop the preprocessing

    
    std::vector<std::vector<float>> raw_targets;            //building the one hot encoder that will be used for the targets
    for (int id : raw_ids) {            //go through all the ids 
        std::vector<float> curr_target(label_to_id.size(), 0.0f);       //making a vector with size of the number of unique classification
        curr_target[id] = 1.0f;                                 //turn the corresponding neuron of that vector into 1, this tells it which classification it is
        raw_targets.push_back(curr_target);             //psuh it into targets
    }

    // shuffle indices and split 70/30
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    //find the maximum and minimum of the values in the training set
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }

    // lambda function of normalize to normalize the vectors
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };
    //normalize the vectors and close the file
    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
}

void preprocess_dry_bean(
    std::vector<std::vector<float>>& training_inputs,
    std::vector<std::vector<float>>& training_targets,
    std::vector<std::vector<float>>& testing_inputs,
    std::vector<std::vector<float>>& testing_targets,
    const std::string filename,int& input_size, int& output_size) {

    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line;
    std:: string dummy;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;
    
    getline(file,dummy);

    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (std::getline(stream, cell, ',')) {
            if (current < 16) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }

    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
}

void preprocess_telescope_poker( std::vector<std::vector<float>>& training_inputs, 
std::vector<std::vector<float>>& training_targets,std::vector<std::vector<float>>& testing_inputs, std::vector<std::vector<float>>& testing_targets,
const std::string filename,int& input_size, int& output_size) {

    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;


    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (std::getline(stream, cell, ',')) {
            if (current < 10) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }
    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
}

void preprocess_letter(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size){
    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;

    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (std::getline(stream, cell, ',')) {
            if (current == 0) {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            } 
            else {
                raw_inputs[index].push_back(std::stof(cell));
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }
    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
 }

void preprocess_segmentation(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size){

    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;

    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (stream >> cell) {
            if (current < 3) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }
    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
 }


void preprocess_optical( std::vector<std::vector<float>>& training_inputs, 
std::vector<std::vector<float>>& training_targets,std::vector<std::vector<float>>& testing_inputs, std::vector<std::vector<float>>& testing_targets,
const std::string filename,int& input_size, int& output_size) {

    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;


    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (std::getline(stream, cell, ',')) {
            if (current < 64) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }
    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
}

void preprocess_Page_Blocks(std::vector<std::vector<float>>& training_inputs,
std::vector<std::vector<float>>& training_targets, std::vector<std::vector<float>>& testing_inputs,
 std::vector<std::vector<float>>& testing_targets,const std::string filename,int& input_size, int& output_size){

    std::ifstream file(filename);
    std::string line;
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;

    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (stream >> cell) {
            if (current < 10) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }
    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
 }

void preprocess_sepsis(
    std::vector<std::vector<float>>& training_inputs, std::vector<std::vector<float>>& training_targets, 
    std::vector<std::vector<float>>& testing_inputs,std::vector<std::vector<float>>& testing_targets, 
    const std::string filename,int& input_size, int& output_size) {

    std::ifstream file(filename);
    if(!file.is_open()){
        std::cerr<< "File could not be opened"<<std::endl;
        return;
    }
    
    std::string line,dummy;
    getline(file,dummy);
    std::vector<std::vector<float>> raw_inputs;
    std::vector<int> raw_ids;
    std::unordered_map<std::string, int> label_to_id;

    int index = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        int current = 0;
        std::string cell;
        std::stringstream stream(line);
        raw_inputs.push_back({});

        while (std::getline(stream, cell, ',')) {
            if (current < 3) {
                raw_inputs[index].push_back(std::stof(cell));
            } 
            else {
                if (label_to_id.find(cell) == label_to_id.end()) {
                    label_to_id[cell] = label_to_id.size();
                }
                raw_ids.push_back(label_to_id[cell]);
            }
            current++;
        }
        index++;
    }

    if (raw_inputs.empty()) return;

    // Build one-hot target vectors using the discovered class count
    std::vector<std::vector<float>> raw_targets;
    for (int id : raw_ids) {
        std::vector<float> curr_target(label_to_id.size(), 0.0f);
        curr_target[id] = 1.0f;
        raw_targets.push_back(curr_target);
    }

    // Shuffle indices and split 80/20
    std::vector<int> indexes(raw_inputs.size());
    for (int i = 0; i < indexes.size(); i++) {
        indexes[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indexes.begin(), indexes.end(), g);

    for (int i = 0; i < indexes.size(); i++) {
        if (i < indexes.size() * 0.7) {
            training_inputs.push_back(raw_inputs[indexes[i]]);
            training_targets.push_back(raw_targets[indexes[i]]);
        } else {
            testing_inputs.push_back(raw_inputs[indexes[i]]);
            testing_targets.push_back(raw_targets[indexes[i]]);
        }
    }

    // Compute per-column min and max strictly from training data
    int num_features = training_inputs[0].size();
    input_size = num_features;
    output_size = training_targets[0].size();
    std::vector<float> min_vals(num_features, std::numeric_limits<float>::max());
    std::vector<float> max_vals(num_features, std::numeric_limits<float>::lowest());

    for (const auto& row : training_inputs) {
        for (int j = 0; j < num_features; j++) {
            min_vals[j] = std::min(min_vals[j], row[j]);
            max_vals[j] = std::max(max_vals[j], row[j]);
        }
    }

    // Normalize both sets using training bounds
    auto normalize = [&](std::vector<std::vector<float>>& dataset) {
        for (auto& row : dataset) {
            for (int j = 0; j < num_features; j++) {
                float range = max_vals[j] - min_vals[j];
                float val = (range > 0.0f) ? (row[j] - min_vals[j]) / range : 0.0f;
                row[j] = std::clamp(val, 0.0f, 1.0f);
            }
        }
    };

    normalize(training_inputs);
    normalize(testing_inputs);
    file.close();
}
