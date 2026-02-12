import torch.optim as optim

# Binary Cross Entropy Loss
criterion = nn.BCELoss()

# Adam optimizer with learning rate of 0.001
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)  # Added weight decay for regularization

# Learning rate scheduler to reduce LR if validation loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5, verbose=True)