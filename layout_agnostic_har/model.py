import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel


class ConvLSTMEncoder(nn.Module):
    def __init__(self, args):
        super(ConvLSTMEncoder, self).__init__()
        self.encoder = Convolutional1DEncoder(args)
        self.rnn = nn.GRU(input_size=128,
                          hidden_size=256,
                          num_layers=2,
                          bidirectional=False,
                          batch_first=True,
                          dropout=0.2)

    def forward(self, inputs):
        z = self.encoder(inputs)
        # Passing through the RNN
        r_out, _ = self.rnn(z, None)

        return r_out


class Convolutional1DEncoder(nn.Module):
    def __init__(self, args):
        super(Convolutional1DEncoder, self).__init__()
        print(args.input_size)
    
        self.encoder = nn.Sequential(
            ConvBlock(args.input_size, 32, kernel_size=args.kernel_size,
                      stride=1, padding=args.padding,
                      padding_mode='reflect'),
            ConvBlock(32, 64, kernel_size=args.kernel_size,
                      stride=1, padding=args.padding,
                      padding_mode='reflect'),
            ConvBlock(64, 128, kernel_size=args.kernel_size,
                      stride=1, padding=args.padding,
                      padding_mode='reflect')
        )
        

    def forward(self, inputs):
        # Tranposing since the Contdost_basicD requires
        inputs = inputs.permute(0, 2, 1)
        encoder = self.encoder(inputs)
        encoder = encoder.permute(0, 2, 1)
       

        return encoder


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1,
                 padding=1, padding_mode='reflect', dropout_prob=0.2):
        super(ConvBlock, self).__init__()

        # 1D convolutional layer
        self.conv = nn.Contdost_basicd(in_channels=in_channels,
                              out_channels=out_channels,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding,
                              padding_mode=padding_mode,
                              bias=False)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, inputs):
        conv = self.conv(inputs)
        relu = self.relu(conv)
        dropout = self.dropout(relu)

        return dropout
    
    
class Classifier(nn.Module):
    def __init__(self, args):
        super(Classifier, self).__init__()

    
        self.args= args
    
        
        if args.method=='naive':
            if args.classifier_model=='convlstm':
                self.encoder = ConvLSTMEncoder(args)
                self.softmax = nn.Linear(256,  args.num_classes)
            elif args.classifier_model=='bilstm':
                self.hidden_size = 64
                self.softmax = nn.Linear(2*self.hidden_size,  args.num_classes)

                self.encoder = nn.LSTM(input_size=args.input_size,
                                hidden_size=self.hidden_size,
                                num_layers=2,
                                bidirectional=True,
                                batch_first=True,
                                dropout=0.2)
           

                #Initialize LSTM weights
                for name, param in self.encoder.named_parameters():
                    if 'weight_ih' in name:  # Input-hidden weights (Kernel)
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:  # Hidden-hidden weights (Recurrent)
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:  # Bias weights, including forget gate bias
                        nn.init.zeros_(param)
                        # Set the forget gate bias to 1 (PyTorch uses a combined bias so need to handle this carefully)
                        n = param.size(0)
                        start, end = n//4, n//2
                        param.data[start:end].fill_(1.)
            
            # Initialize Dense layer weights
            nn.init.xavier_uniform_(self.softmax.weight)
            nn.init.zeros_(self.softmax.bias)

        elif args.method =='finetuning':
            
            if args.sentence_encoder_name == 'all-distilroberta-v1':
                
                self.encoder = AutoModel.from_pretrained('sentence-transformers/all-distilroberta-v1')
            elif args.sentence_encoder_name == 'sentence-t5-base':
                self.encoder = AutoModel.from_pretrained('sentence-transformers/sentence-t5-base')
                
            self.softmax = nn.Linear(768,  args.num_classes)
                


    def forward(self, inputs, attention_mask=None):
     
        if self.args.method=='naive':
            if self.args.classifier_model=='convlstm':
                encoder = self.encoder(inputs)
                softmax = self.softmax(encoder[:, -1, :])
            elif self.args.classifier_model =='bilstm':
                lstm_output, (h,c)  = self.encoder(inputs)
                softmax = self.softmax(lstm_output[:,-1,:])
        elif self.args.method=='finetuning':
           
            model_output = self.encoder(inputs, attention_mask=attention_mask)[0]

            
            sentence_embeddings = torch.mean(model_output, dim=1)
            sentence_embeddings = F.normalize(sentence_embeddings, dim=-1)
            
          
            
            softmax = self.softmax(sentence_embeddings)

           
      
        return softmax

    def load_pretrained_weights(self, args, few_shot=False):
        state_dict_path = os.path.join(args.saved_model)

        print('Loading the pre-trained weights')
        checkpoint = torch.load(state_dict_path, map_location=args.device)
       
        pretrained_checkpoint = checkpoint['model_state_dict']

        model_dict = self.state_dict()

        if args.method=="naive":
            
            updated_checkpoints = {}
            for k, v in pretrained_checkpoint.items():
                updated_checkpoints[ k] = v
            

                            
            # What weights are *not* copied
            missing = \
                {k: v for k, v in updated_checkpoints.items() if
                k not in model_dict}
            print("The weights from saved model not in classifier are: {}".format(
                missing.keys()))

            missing = \
                {k: v for k, v in model_dict.items() if
                k not in updated_checkpoints}
            print("The weights from classifier not in the saved model are: {}"
                .format(missing.keys()))
            
            
        

        self.load_state_dict(updated_checkpoints, False)
        


        return

    def freeze_encoder_layers(self):
        """
        To set only the softmax to be trainable
        :return: None, just setting the encoder part as
        frozen
        """
        # First setting the model to eval
        
        self.encoder.eval()

        # Then setting the requires_grad to False
        for param in self.encoder.parameters():
            param.requires_grad = False

        return
