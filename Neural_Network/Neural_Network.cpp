#include "Neural_Network.hpp"

void forward(               //forwarding function
    const std::vector<float>& inputs,const std:: vector<float>& biases, 
    std::vector<std::vector<float>>& weights, std::vector<float>& activation){
        for(int i = 0; i < weights.size(); i++){        //go through each neuron of the current layer
            float z = biases[i];                        //add the bias to a float z
            for(int j = 0; j < inputs.size(); j++){     //going through each input of neuron i
                z +=(weights[i][j] * inputs[j]);        //sum up the inputs*weights to z
            }
            float a= 1/(1+exp(-z));                     //put it through an activation function
            activation[i]=a;                        //have the corresponding output of node i equal the value calculated
        }    
}

void backpropagation            //back propagation
(const std:: vector<std::vector<float>>& activation,
 const std:: vector<float>& inputs,
 const std:: vector<float>& targets,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases,std:: vector<std::vector<float>>& errors,
 float learning_rate
){
    for(int i = 1; i< activation.size(); i++){          //resets all the errors back to 0 for clean calculation
        errors[i].resize(activation[i].size(),0);
    }
    for(int i = errors.size()-1; i > 0; i--){           //starting from the last layer of the neural network, that being the output layer
       for(int j = 0; j < errors[i].size(); j++){       //go through each neuron of layer i
            float curr_out = activation[i][j];          //extract the current neurons output      
            if(i == errors.size()-1){                   //if we're at the output layer
                errors[i][j] = curr_out *(1 - curr_out) * (targets[j] - curr_out);          //calculate the error based on how far it is from targey
            }
            else{               //else
               errors[i][j] = 0;            //set the current error to a 0
               for(int k = 0; k < errors[i+1].size(); k++){         //sum up the error weigh the current node has on the next node
                    errors[i][j]+= (errors[i+1][k] * weights[i][k][j]);
               }
               errors[i][j] *= (curr_out *(1 - curr_out));          //multiply by (curr_out *(1-curr_out))
            }
            /*what each number in the 2D vector errors represents is 
            the derivative in terms of weight of the loss function,
            the loss functio being used being MSE*/           
       }
    }

    for(int i = errors.size()-1; i > 0; i--){           //go through each layer of the network
        const std::vector<float>& prev_activation = (i == 1 ) ? inputs : activation[i-1];       //check if you're at the layer right after the input, this matters later
       for(int j = 0; j < errors[i].size(); j++){               // go through each node
            biases[i-1][j] += (learning_rate * errors[i][j]);   //add each bias by the delta biase = learning step * erro weight
            for(int k = 0; k < weights[i-1][j].size(); k++){    //go through all the weights of the current neuron
                weights[i-1][j][k] +=(learning_rate * errors[i][j] *prev_activation[k]);
                //change the weight by learning rate * error * previous input from neuron k
            }
       }
    }
}

void train                  //train function
(const std::vector<std::vector<float>>& inputs,
 const std::vector<std::vector<float>>& targets, 
 std::vector<std::vector<float>>& activations,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases, std:: vector<std::vector<float>>& errors,
 float learning_rate,int max_epochs, float error_threshold){
    int epochs = 0;
    float avg_loss = std::numeric_limits<float>::max();
    
    while(epochs < max_epochs && avg_loss > error_threshold){           
        //while loop that goes for max_epochs loop and checks if the average loss is less than the error threshold
        float total_error = 0;                  //total error starts at 0
        for(int i = 0; i < inputs.size(); i++){         //go through the inputs from the parameter inputs
            for(int j = 0; j < activations.size(); j++){        //forward the input through the neural network
                if(j == 0){
                    forward(inputs[i],biases[j],weights[j],activations[j+1]);
                }
                else if(j+1 != activations.size()){
                    forward(activations[j],biases[j],weights[j],activations[j+1]);
                }
            }
            //once the output is calculated, back propagate and change weights and biases of the network 
            backpropagation(activations,inputs[i],targets[i],weights,biases,errors,learning_rate);
            for(int j = 0; j< targets[i].size(); j++){          //calculate the total error
                total_error += ((targets[i][j] - activations.back()[j])*(targets[i][j] - activations.back()[j]));
            }
        }
        avg_loss = total_error/inputs.size();       //calculate the average loss
        if(avg_loss < error_threshold){             //if the average loss is less than the threshold, it would likely leave the loop early
            std::cout<< "Left early for neuron number " << activations[1].size() <<"\n";
        }
        epochs++;               //otherwise increment epochs
    }
 }

void init           //initialization function
(
 std::vector<std::vector<float>>& activations,
 std:: vector<std::vector<float>>& errors,
 std::vector<std::vector<std::vector<float>>>& weights,
 std:: vector<std::vector<float>>& biases,
 std::vector<int>& topology){
    std::mt19937 gen(std::random_device{}());
    activations.resize(topology.size());                //resize each 2D/3D vector based on topology and start all values with 0
    weights.resize(topology.size()-1);
    biases.resize(topology.size()-1);
    errors.resize(topology.size());
    for(int i = 0; i < topology.size(); i++){
        activations[i].resize(topology[i],0);
        errors[i].resize(topology[i],0);
        if(i != 0){
            float limit = std::sqrt(6.0/(topology[i]+topology[i-1]));
            std::uniform_real_distribution<float> dist(-limit, limit);
            biases[i-1].resize(topology[i],0);
            weights[i-1].resize(topology[i]);
            for(int j = 0; j < weights[i-1].size(); j++){
                weights[i-1][j].resize(topology[i-1]);
                for(int k = 0; k < topology[i-1]; k++){
                    weights[i-1][j][k] = dist(gen);             //with the exception of the weights
                }
            }
        }
    }
 }

int predict                 //classification function
(const std::vector<float>& inputs,
 std::vector<std::vector<float>>& activations,
 std::vector<std::vector<std::vector<float>>>& weights,
 const std:: vector<std::vector<float>>& biases){
    activations[0] = inputs;                //take the current input and put it as the very first vector of activations
    for(int i = 0; i < activations.size()-1; i++){          
        //forwards the inputs and the changed outputs of each layer as a result of the new input through the whole network
        forward(activations[i],biases[i],weights[i],activations[i+1]);
    }
    int best = 0;               //the output neuron with the highest score would be the predicted classification picked by the network
    for(int j = 0 ; j < activations.back().size(); j++){
        if(activations.back()[j] > activations.back()[best]){
            best = j;
        }
    }
    return best;
}

void validation(){
    std::vector<std::vector<float>> input = {{0,0},{0,1},{1,0},{1,1}};
    std::vector<std::vector<float>> targets ={{1,0},{0,1},{0,1},{1,0}};
    std::vector<int> topology = {2,4,2};
    float error_threshold = 0.03f;
    float learning_step = 0.5;
    int epoch = 5000;
    std::vector<std::vector<float>> activations, biases, errors;
    std::vector<std::vector<std::vector<float>>> weights;
    init(activations,errors,weights,biases,topology);
    train(input,targets,activations,weights,biases,errors,learning_step,epoch,error_threshold);

    int correct = 0;
    for(int i = 0; i < input.size(); i++){
        int predicted = predict(input[i],activations,weights,biases);
        std::cout<< "Input Data: ";
        for(int j =0; j < input[i].size(); j++){
            std::cout<< input[i][j]<<" ";
        }
        std::cout<< "| Predicted: " << predicted <<" | Result: ";
        if(targets[i][predicted] == 1) {
            correct++;
            std::cout<< "Correct\n";
        }
        else{
            std::cout<<"Incorrect\n";
        }
    }
    std::cout<<"Percentage Correct: " << correct*100.0/input.size() <<std::endl;
    return; 
}
