import torch
import torch.nn as nn
import torch.nn.functional as F

class ParkinsonsClassifier(nn.Module):
    def __init__(self, input_size):
        super(ParkinsonsClassifier, self).__init__()
        
        # First hidden layer - widened for more features
        self.fc1 = nn.Linear(input_size, 128)  # Increased from 64 to handle more features
        self.dropout1 = nn.Dropout(0.3)  # Increased dropout for regularization
        
        # Second hidden layer
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.3)
        
        # Third hidden layer (added)
        self.fc3 = nn.Linear(64, 32)
        self.dropout3 = nn.Dropout(0.2)
        
        # Output layer
        self.fc4 = nn.Linear(32, 1)
        
    def forward(self, x):
        # Pass through first hidden layer with ReLU activation
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        # Pass through second hidden layer with ReLU activation
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        # Pass through third hidden layer with ReLU activation
        x = F.relu(self.fc3(x))
        x = self.dropout3(x)
        
        # Output layer with sigmoid activation for binary classification
        x = torch.sigmoid(self.fc4(x))
        return x

# Initialize the model with the correct input size
# Will be set in the main script after loading data