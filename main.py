import torch
#import numpy as np
#import pandas as pd
import matplotlib.pyplot as plt
#import seaborn as sns
import os

# Import your modules (adjust paths as needed)
from neural_architecture import ParkinsonsClassifier
# Ensure your file imports are correctly set up

def main():
    print("Loading and preprocessing data...")
    # Execute code from pytorch_data.py to load and preprocess data
    
    # Code from pytorch_data.py would go here...
    # Make sure to define X_train_tensor, y_train_tensor, etc.
    
    print(f"Data loaded. Features shape: {X_train.shape}")
    
    # Execute code from pytorch_datasets_loaders.py to create DataLoaders
    
    # Code from pytorch_datasets_loaders.py would go here...
    
    print("Creating and training model...")
    # Initialize model
    input_size = X_train.shape[1]
    model = ParkinsonsClassifier(input_size)
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Define loss function and optimizer (from loss_function_organizer.py)
    # Note that this duplicates code from training_loop.py
    import torch.optim as optim
    import torch.nn as nn
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5, verbose=True)
    
    # Create a function to train the model (based on training_loop.py)
    def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=100, patience=10):
        """Train the model with early stopping"""
        # For tracking metrics
        best_val_loss = float('inf')
        no_improve_epochs = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            running_loss = 0.0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                # Zero the parameter gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(inputs)
                
                # Calculate loss
                loss = criterion(outputs, labels)
                
                # Backward pass and optimize
                loss.backward()
                optimizer.step()
                
                # Track loss
                running_loss += loss.item() * inputs.size(0)
            
            # Calculate average training loss
            epoch_train_loss = running_loss / len(train_loader.dataset)
            train_losses.append(epoch_train_loss)
            
            # Validation phase
            model.eval()
            running_val_loss = 0.0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    running_val_loss += loss.item() * inputs.size(0)
            
            # Calculate average validation loss
            epoch_val_loss = running_val_loss / len(val_loader.dataset)
            val_losses.append(epoch_val_loss)
            
            # Update learning rate based on validation loss
            scheduler.step(epoch_val_loss)
            
            # Print metrics
            print(f'Epoch {epoch+1}/{num_epochs}, '
                  f'Train Loss: {epoch_train_loss:.4f}, '
                  f'Validation Loss: {epoch_val_loss:.4f}')
            
            # Check for early stopping
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                # Save best model
                torch.save(model.state_dict(), 'best_parkinsons_model.pt')
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= patience:
                    print(f'Early stopping triggered after {epoch+1} epochs')
                    break
        
        # Load best model
        model.load_state_dict(torch.load('best_parkinsons_model.pt'))
        return model, train_losses, val_losses
    
    # Train the model
    trained_model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler
    )
    
    # Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_history.png')
    plt.show()
    
    print("Evaluating model...")
    # Execute code from model_evaluation.py to evaluate the model
    from model_evaluation import evaluate_model
    
    # Move data to appropriate device
    test_results = evaluate_model(trained_model, test_loader, device)
    
    print("Analyzing feature importance...")
    # Execute code from feature_import_analysis.py to analyze feature importance
    from feature_import_analysis import analyze_feature_importance, plot_bacterial_patterns
    
    feature_importance = analyze_feature_importance(trained_model, feature_names)
    print("\nTop 10 most important features:")
    print(feature_importance.head(10))
    
    # Plot patterns for top bacterial species
    plot_bacterial_patterns(data, feature_importance)
    
    print("\nDone! Results saved as PNG files.")

if __name__ == "__main__":
    main()