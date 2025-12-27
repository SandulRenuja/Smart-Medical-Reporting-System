import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import copy # Needed to save the best model state    

# --- Main execution block ---
if __name__ == '__main__':
    # --- Configuration ---
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 50 # We can set a higher max epochs, early stopping will find the best one
    LEARNING_RATE = 0.001
    TRAIN_DIR = 'dataset/train'
    TEST_DIR = 'dataset/test'
    MODEL_SAVE_PATH = 'backend/heart_disease_model.pth'

    # --- Early Stopping Configuration ---
    # 'patience' is the number of epochs to wait for improvement before stopping
    PATIENCE = 5

    # --- Data Transformations ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # --- Load Data ---
    print("--- Loading Data ---")
    image_datasets = {
        'train': datasets.ImageFolder(TRAIN_DIR, data_transforms['train']),
        'test': datasets.ImageFolder(TEST_DIR, data_transforms['test'])
    }

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        'test': DataLoader(image_datasets['test'], batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    print(f"Classes found: {class_names}")
    print(f"Number of classes: {num_classes}")

    # --- Model Definition ---
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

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
    print("\n--- Starting Model Training ---")
    for epoch in range(EPOCHS):
        print(f'Epoch {epoch+1}/{EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'test']: # 'test' here is our validation set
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
            
            # --- Early Stopping Logic ---
            # We track validation loss as it's a more stable metric than accuracy.
            if phase == 'test':
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    early_stopping_counter = 0
                    # Save the best model's state
                    best_model_state = copy.deepcopy(model.state_dict())
                    print("Validation loss improved. Saving model state.")
                else:
                    early_stopping_counter += 1
                    print(f"Validation loss did not improve. Counter: {early_stopping_counter}/{PATIENCE}")

        # Check if we should stop early
        if early_stopping_counter >= PATIENCE:
            print("\n--- Early stopping triggered! ---")
            break

    print("\n--- Model Training Complete ---")

    # --- Save the Best Performing Model ---
    if not os.path.exists('backend'):
        os.makedirs('backend')

    if best_model_state:
        # Load the best model state before saving
        model.load_state_dict(best_model_state)
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Best model saved successfully to {MODEL_SAVE_PATH}")
    else:
        # Fallback in case training stops after 1 epoch
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("Training was too short. Saving final model state.")

