#include <iostream>
#include <string>
#include <fstream>
#include <chrono>
#include <cstdlib>
#include <malloc.h>
#include <limits>
#include "preprocessor/preprocessor.hpp"
#include "Neural_Network/Neural_Network.hpp"


size_t current_bytes =0;                                    //global variable representing the current # of bytes    
size_t stage_peak_bytes =0;                                 //global variable representing the peak memory usage of each stage

struct StageMetrics {                                       //this is for later to print out the result of times and memory usage at the end
    long long duration_usec;
    size_t peak_mem_bytes;
    long long net_mem_bytes;
};


void* operator new(size_t size) {                                             //overloads the new operator so that each time a new is called
    void* ptr =malloc (size);       
    if (ptr != nullptr){                                                 //as long as the new ptr isn't a nullptr
        current_bytes += _msize(ptr);                                 //the size of that ptr is added to the global variable current_bytes
        stage_peak_bytes = std::max(stage_peak_bytes, current_bytes);    //the peak is taken by comparing current bytes to the current peak bytes
    }
    return ptr;
}

void operator delete(void* ptr,size_t size) noexcept {          //overloads the delete operation so that when delete is called with a designated number of bytes
    if (current_bytes>= size) current_bytes -= size;          //as long as the global current variable is equal to or more than the bytes specified to remove
    free(ptr);                                              //free the pointer
}

void operator delete(void* ptr) noexcept {              //similar as the abover overload but instead its just the pointer itself
    if (ptr != nullptr) current_bytes -= _msize (ptr);
    free(ptr);
}

template <typename Func>                                          //template to represent the function
StageMetrics measureStage(const std::string& stageName,std::ofstream& outfile, Func func) {         //this is the function used each time a stage of the algorithm is called
    auto start_time= std::chrono::high_resolution_clock::now();     //timer is started
    auto start_mem= current_bytes;                             //the start memory is first set as whatever the current memory is
    stage_peak_bytes = current_bytes;                           //peak memory is also set as the current number of bytes

    func();                                                     //function is executed
    auto end_time =std::chrono::high_resolution_clock::now();        //end time is counted
    auto duration_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();           //the duration is calculated
    auto peak_mem_usage= stage_peak_bytes - start_mem;                                                             //the peak memory usage is calculated by subtracting the peak memory to the start memory
    auto net_mem = static_cast<long long>(current_bytes) - static_cast<long long>(start_mem);

    outfile << stageName << ": " << duration_time << " usec" << " | Peak Memory: " << peak_mem_usage << " Bytes"<< " | Net Memory: " << net_mem << " Bytes\n";         //the result for this specific stage is printed out
    return {duration_time,peak_mem_usage,net_mem};              //return all parameters in the struct stagemetrics
}





int main(){
    std::string filename = "Dry_Bean_Dataset.csv";
    int input,output;
    std::ofstream result("Time&MemoryUsage_Optimized_Experiment_Learningstep.txt");
    std:: vector<std::vector<float>> training_data, training_target, testing_data, testing_target;

    validation();

    int attempts;
    float learning_step;
    float total_accuracy_single=  0.0f;
    float total_accuracy_double = 0.0f;
    float error_threshold;
    float accuracy;
    int epoch;

    int num_of_hidden_neurons;

    std::cout << "Enter number of loops to run: ";
    while(!(std::cin >> attempts) || attempts <= 0){
        std::cout<<"Invalid input, please input an integer number\n";
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); 
    }

    std::cout << "Enter number of neurons for hidden layer: ";
    while(!(std::cin >> num_of_hidden_neurons) || num_of_hidden_neurons <= 0){
        std::cout<<"Invalid input, please input an integer number\n";
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); 
    }

    std::cout << "Enter number of loops for training: ";
    while(!(std::cin >> epoch) || epoch <= 0){
        std::cout<<"Invalid input, please input a integer number\n";
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); 
    }

    std::cout << "Enter learning step (decimal number): ";
    while(!(std::cin >> learning_step) || learning_step <= 0.0f){
        std::cout<<"Invalid input, please input a decimal number\n";
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); 
    }

    std::cout << "Enter error threshold (decimal number): ";
    while(!(std::cin >> error_threshold) || error_threshold <= 0.0f){
        std::cout<<"Invalid input, please input a decimal number\n";
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); 
    }

    std::cout << "Running...\n" << std::endl;


    StageMetrics s1 =measureStage("Stage 1: Encoding/Preprocessing ",result,[&](){
        preprocess_dry_bean(training_data,training_target,testing_data,testing_target,filename,input,output);
    });

    for(int i = 0; i < attempts; i++){
        std:: vector<std::vector<float>> activations, biases, errors;
        std::vector<std::vector<std::vector<float>>> weights;
    
        std::vector<int> topology = {input,num_of_hidden_neurons,output};
        result << "\n======Number of Hidden Neurons: "<<num_of_hidden_neurons<<"======\n";

        StageMetrics s1_5 =measureStage("Stage 2 : Initialization",result,[&](){
            init(activations,errors,weights,biases,topology);
        });

        StageMetrics s2 = measureStage("Stage 3: Training",result,[&](){
            train(training_data,training_target,activations,weights,biases,errors,learning_step,epoch,error_threshold);
        });
    
        int correct, incorrect;
        correct=incorrect=0;


        StageMetrics s3 = measureStage("Stage 4: Prediction",result,[&](){
            for(int j = 0; j < testing_data.size(); j++){
                int predicted = predict(testing_data[j],activations,weights,biases);
                if(testing_target[j][predicted] != 1){
                    incorrect++;
                }

                else{
                    correct++;
                }
            }
        });

        accuracy = correct*100.0 / (incorrect+correct);
        total_accuracy_single += accuracy;
        result<<"Attempt "<< i << " Percent Correct: "<< accuracy <<std::endl;
        result<< "Total Time: "<<s1_5.duration_usec + s2.duration_usec + s3.duration_usec <<std::endl;
        topology = {input,num_of_hidden_neurons,num_of_hidden_neurons,output};
        result << "======Double Hidden Layer======\n";

        StageMetrics double_2 =measureStage("Stage 2 : Initialization",result,[&](){
            init(activations,errors,weights,biases,topology);
        });

        StageMetrics double_3 = measureStage("Stage 3: Training",result,[&](){
            train(training_data,training_target,activations,weights,biases,errors,learning_step,epoch,error_threshold);
        });
    
        correct=incorrect=0;


        StageMetrics double_4 = measureStage("Stage 4: Prediction",result,[&](){
            for(int j = 0; j < testing_data.size(); j++){
                int predicted = predict(testing_data[j],activations,weights,biases);
                if(testing_target[j][predicted] != 1){
                    incorrect++;
                }

                else{
                    correct++;
                }
            }
        });

        accuracy = correct*100.0 / (incorrect+correct);
        total_accuracy_double += accuracy;
        result<<"Attempt " << i << " Percent Correct: "<< accuracy <<std::endl;
        result<< "Total Time: "<<double_2.duration_usec + double_3.duration_usec + double_4.duration_usec <<std::endl;

    }
    result << "\nAverage Accuracy Single Layer: " << total_accuracy_single/attempts << "\n";
    result << "Average Accuracy Double Layer: " << total_accuracy_double/attempts <<"\n";


    result.close();
    std::cout<< "Done." << std::endl;

    return 0;


}
