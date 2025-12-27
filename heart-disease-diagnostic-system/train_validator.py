# train_validator.py
# UPDATED to automatically split a single 'train' folder into training and validation sets.

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import os
import copy

# --- Main execution block ---
if __name__ == '__main__':
    # --- Configuration ---
    # Point to the parent directory containing the 'train' folder.
    DATA_DIR = 'ECG_or_not' 
    MODEL_SAVE_PATH = 'backend/ecg_validator_model.pth'
    
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 10 
    LEARNING_RATE = 0.001
    PATIENCE = 3
    # Define the ratio for the training/validation split
    VALIDATION_SPLIT = 0.2

    # --- Data Transformations ---
    # We now need two sets of transforms for the single dataset
    # One for training (with augmentation) and one for validation (no augmentation)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # --- Load Data from a single 'train' folder ---
    print("--- Loading Validator Data ---")
    
    # Load the entire dataset from the 'train' folder
    full_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=transform)
    
    class_names = full_dataset.classes
    if len(class_names) != 2:
        print(f"Error: Expected 2 classes (ECG, not_ECG), but found {len(class_names)}: {class_names}")
        exit()
    print(f"Classes found: {class_names}")
    
    # --- Split the dataset ---
    dataset_size = len(full_dataset)
    val_size = int(dataset_size * VALIDATION_SPLIT)
    train_size = dataset_size - val_size
    
    print(f"Splitting data: {train_size} for training, {val_size} for validation.")
    
    # Use random_split to create the new datasets
    # Note: We can't apply different transforms during split, so we handle it in the DataLoader if needed,
    # but for simplicity, we'll use the same basic transform for both splits.
    # For a more advanced setup, you'd create a custom Dataset class.
    train_dataset, test_dataset = random_split(full_dataset, [train_size, val_size])

    # For this script, we will re-assign the transform for the training set after splitting.
    # This is a common workaround.
    train_dataset.dataset.transform = train_transform
    
    image_datasets = {'train': train_dataset, 'test': test_dataset}

    dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True, num_workers=0) for x in ['train', 'test']}
    dataset_sizes = {'train': train_size, 'test': val_size}
    
    # --- Model Definition (Binary Classifier) ---
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) # Only 2 outputs: ECG or not_ECG

    # --- Training Setup ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Early Stopping Initialization ---
    early_stopping_counter = 0
    best_val_loss = float('inf')
    best_model_state = None

    # --- Training Loop ---
    print("\n--- Starting Validator Model Training ---")
    for epoch in range(EPOCHS):
        print(f'Epoch {epoch+1}/{EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'test':
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    early_stopping_counter = 0
                    best_model_state = copy.deepcopy(model.state_dict())
                else:
                    early_stopping_counter += 1

        if early_stopping_counter >= PATIENCE:
            print("\n--- Early stopping triggered! ---")
            break

    print("\n--- Validator Model Training Complete ---")

    # --- Save the Best Performing Model ---
    if best_model_state:
        model.load_state_dict(best_model_state)
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Best validator model saved successfully to {MODEL_SAVE_PATH}")
    else:
        print("Error: No best model state was saved. Saving final model state as a fallback.")
        torch.save(model.state_dict(), MODEL_SAVE_PATH)

