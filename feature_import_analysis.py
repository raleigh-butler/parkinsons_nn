import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_feature_importance(model, feature_names):
    """
    Analyze feature importance based on the weights of the neural network's first layer.
    
    Args:
        model: Trained neural network model
        feature_names: List of feature names corresponding to input features
        
    Returns:
        DataFrame with features ranked by importance
    """
    # Get weights from the first layer
    weights = model.fc1.weight.data.cpu().numpy()
    
    # Calculate absolute importance (average magnitude across all neurons)
    importance = np.abs(weights).mean(axis=0)
    
    # Ensure feature_names length matches importance length
    if len(feature_names) != len(importance):
        print(f"Warning: Feature names length ({len(feature_names)}) doesn't match importance length ({len(importance)})")
        # Use generic feature names if there's a mismatch
        feature_names = [f"Feature_{i}" for i in range(len(importance))]
    
    # Create feature importance dataframe
    feature_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    # Plot top 20 most important features
    plt.figure(figsize=(12, 8))
    top_features = feature_imp.head(20)
    sns.barplot(x='Importance', y='Feature', data=top_features)
    plt.title('Top 20 Features by Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.show()
    
    return feature_imp

# Function to visualize bacterial patterns in the data
def plot_bacterial_patterns(data, top_features, n=10):
    """
    Create a visualization showing the differences in bacterial prevalence
    between Parkinson's and Control groups for top features.
    
    Args:
        data: Original dataframe with bacterial data
        top_features: DataFrame with feature importance ranking
        n: Number of top features to visualize
    """
    # Extract bacterial names from feature names (strip any prefixes)
    bacterial_names = []
    for feature in top_features['Feature'].head(n):
        if feature in ['%Parkinsons', '%Controls']:
            bacterial_names.append(feature)
        elif 'Park_' in feature:
            bacterial_names.append(feature.replace('Park_', ''))
        elif 'Ctrl_' in feature:
            bacterial_names.append(feature.replace('Ctrl_', ''))
        else:
            bacterial_names.append(feature)
    
    # For the top bacterial species, plot their prevalence
    plt.figure(figsize=(14, 10))
    
    for i, bacterial in enumerate(bacterial_names[:n]):
        if bacterial in ['%Parkinsons', '%Controls']:
            continue
            
        # Find the bacterial species in the original data
        row = data[data['Human Readable Name'] == bacterial]
        
        if not row.empty:
            # Extract values
            park_val = row['%Parkinsons'].values[0]
            ctrl_val = row['%Controls'].values[0]
            
            # Plot
            plt.subplot(n//2 + n%2, 2, i+1)
            plt.bar(['Parkinson\'s', 'Control'], [park_val, ctrl_val])
            plt.title(f"{bacterial}")
            plt.ylabel('Prevalence (%)')
    
    plt.tight_layout()
    plt.savefig('top_bacteria_prevalence.png')
    plt.show()

# This will be called in the main script after training