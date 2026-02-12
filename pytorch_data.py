import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

def load_and_preprocess_data(data_file='data/parkinsons_data.csv'):
    """
    Load and preprocess the Parkinson's dataset.
    
    Args:
        data_file: Path to the CSV file
        
    Returns:
        Dictionary containing processed data and metadata
    """
    print(f"Loading data from {data_file}")
    
    try:
        # Load the data
        data = pd.read_csv(data_file)
        print(f"Data loaded successfully with shape: {data.shape}")
    except FileNotFoundError:
        print(f"Error: Could not find file {data_file}")
        print("Checking current directory for the file...")
        import os
        print(f"Current directory: {os.getcwd()}")
        print(f"Files in directory: {os.listdir('.')}")
        if 'data' in os.listdir('.'):
            print(f"Files in data directory: {os.listdir('data')}")
        raise
    
    # Extract basic features - using only the percentage columns for simplicity
    # This approach is more compatible with NumPy 2.x
    X = data[['%Parkinsons', '%Controls']].values
    
    # Create binary labels: 1 for Parkinson's, 0 for Control
    # For each row, determine if it's more prevalent in Parkinson's
    y = (data['%Parkinsons'] > data['%Controls']).astype(int).values
    
    print(f"Created features (X) with shape: {X.shape}")
    print(f"Created labels (y) with shape: {y.shape}")
    print(f"Positive class count: {np.sum(y)}, Negative class count: {len(y) - np.sum(y)}")
    
    # Split data into train, validation, and test sets
    # First, separate out the test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    
    # Then split the remaining data into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.18, random_state=42, stratify=y_train_val)
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor.view(-1, 1))
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor.view(-1, 1))
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor.view(-1, 1))
    
    # Create dataloaders
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Save feature names for later interpretation
    feature_names = ['%Parkinsons', '%Controls']
    
    # Return all the processed data as a dictionary
    return {
        'data': data,  # Original dataframe
        'X_train': X_train, 
        'X_val': X_val, 
        'X_test': X_test,
        'y_train': y_train, 
        'y_val': y_val, 
        'y_test': y_test,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'feature_names': feature_names,
        'input_size': X_train.shape[1],
        'scaler': scaler  # Save for later preprocessing
    }

# If this file is run directly, test the data loading function
if __name__ == "__main__":
    print("Testing data loading and preprocessing...")
    try:
        result = load_and_preprocess_data()
        print("Data loaded and preprocessed successfully!")
        
        # Test a batch from the data loader
        for inputs, labels in result['train_loader']:
            print(f"Batch shape: inputs={inputs.shape}, labels={labels.shape}")
            break
            
    except Exception as e:
        print(f"Error during testing: {str(e)}")