"""
Basic training script for the PIFC framework.

This script implements the basic training pipeline including:
- Multi-view contrastive learning
- Age and gender prediction
- Functional connectivity reconstruction
- Early stopping and model checkpointing
"""

import os
import sys
import logging
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader

# Add project path
sys.path.append('../../')
from pifc.models import BasicCNN, DownStream, Rebuild, UnifiedModel
from pifc.losses import NTXentLoss, pearson_loss, pearson_loss_batch_dim1, WarmupDynamicLoss
from pifc.utils import set_seed, accuracy, fill_nan_with_column_mean, replace_inf_tensor
from pifc.dataloader import FCDataset


def custom_collate(batch):
    """Organize data into dictionary format."""
    return {
        'dataset': [item['dataset'] for item in batch],
        'short_fc': [item['short_fc'] for item in batch],
        'long_fc': [item['long_fc'] for item in batch],
        'static_fc': [item['static_fc'] for item in batch],
        'age': [item['age'] for item in batch],
        'gender': [item['gender'] for item in batch],
        'behavior': [item['behavior'] for item in batch],
    }


def init_weights(m):
    """Initialize model weights."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def forward_and_compute_loss(model, batch, device, warmup_loss, temp=0.07, is_training=True):
    """Forward pass and loss computation."""
    try:
        # Process input data
        view1 = torch.from_numpy(np.vstack(batch['short_fc'])).float().to(device)
        view2 = torch.from_numpy(np.vstack(batch['long_fc'])).float().to(device)
        age = torch.from_numpy(np.vstack(batch['age'])).float().to(device)
        age = (age - age.min()) / (age.max() - age.min())  # Normalize age
        gender = torch.from_numpy(np.vstack(batch['gender'])).float().to(device)
        static_fc = torch.from_numpy(np.vstack(batch['static_fc'])).float().to(device)
        
        # Data preprocessing
        view1 = fill_nan_with_column_mean(view1)
        view1 = replace_inf_tensor(view1)
        view2 = fill_nan_with_column_mean(view2)
        view2 = replace_inf_tensor(view2)
        
        with torch.set_grad_enabled(is_training):
            # Forward pass for both views
            features1, age_pred1, gender_pred1, rebuild1 = model(view1)
            features2, age_pred2, gender_pred2, rebuild2 = model(view2)
            
            # Calculate losses
            step_loss_dict = {}
            
            # Age prediction loss
            step_loss_dict['age_loss1'] = warmup_loss(
                pearson_loss_batch_dim1(age_pred1, age), F.mse_loss(age_pred1, age)
            )
            step_loss_dict['age_loss2'] = warmup_loss(
                pearson_loss_batch_dim1(age_pred2, age), F.mse_loss(age_pred2, age)
            )
            
            # Gender prediction loss
            step_loss_dict['gender_loss1'] = F.binary_cross_entropy_with_logits(gender_pred1, gender)
            step_loss_dict['gender_loss2'] = F.binary_cross_entropy_with_logits(gender_pred2, gender)
            
            # Reconstruction loss
            step_loss_dict['rebuild_loss1'] = F.mse_loss(rebuild1, static_fc) + pearson_loss(rebuild1, view1)
            step_loss_dict['rebuild_loss2'] = F.mse_loss(rebuild2, static_fc) + pearson_loss(rebuild2, view2)
            
            # Contrastive loss
            step_loss_dict['contrastive_loss'] = NTXentLoss(temp)(features1, features2)
            
            # Calculate accuracy
            acc = accuracy(features1, features2)
            phase = "Train" if is_training else "Val"
            print(f"{phase} Accuracy: {acc:.4f}")
            
            # Loss weights
            loss_weights = {
                'age_loss1': 1.0,
                'age_loss2': 1.0,
                'gender_loss1': 1.0,
                'gender_loss2': 1.0,
                'rebuild_loss1': 1.0,
                'rebuild_loss2': 1.0,
                'contrastive_loss': 1.0
            }
            
            # Calculate total loss
            total_loss = sum(loss_weights[k] * v for k, v in step_loss_dict.items())
            
            # Print losses
            phase_name = "training" if is_training else "validation"
            print(f"\n{phase_name} loss")
            print("Loss values:")
            for name, value in step_loss_dict.items():
                print(f"{name}: {value.item():.4f}")
            print(f"Total loss: {total_loss.item():.4f}")
            
            return total_loss, step_loss_dict
            
    except Exception as e:
        print(f"Error in forward pass: {str(e)}")
        raise e


def train_model(model, train_dataloader, val_dataloader, optimizer, device, 
                logger_name, logger, epochs=500, val_epoch=1, early_stop=10, temp=0.07):
    """Main training function."""
    # Early stopping variables
    best_loss = float('inf')
    early_stop_count = 0
    warmup_loss = WarmupDynamicLoss(warmup_epochs=5, max_lambda=0.5, temp=0.1, device=device)
    
    # Training loop
    for epoch in range(epochs):
        warmup_loss.set_epoch(epoch)
        try:
            # Training phase
            model.train()
            train_loss = 0
            batch_count = 0
            
            for i, batch in enumerate(train_dataloader):
                optimizer.zero_grad()
                
                total_loss, step_loss_dict = forward_and_compute_loss(
                    model, batch, device, warmup_loss, temp, is_training=True
                )
                
                # Backward pass
                total_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Accumulate loss
                train_loss += total_loss.item()
                batch_count += 1
                
                # Log to wandb
                wandb.log({f"train_{k}": v.item() for k, v in step_loss_dict.items()})
                logger.info({f"train_{k}": v.item() for k, v in step_loss_dict.items()})
            
            # Record average training loss
            avg_train_loss = train_loss / max(1, batch_count)
            wandb.log({"train_loss": avg_train_loss, "epoch": epoch + 1})
            logger.info(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}")
            
            # Validation phase
            if (epoch + 1) % val_epoch == 0:
                model.eval()
                val_loss = 0
                val_batch_count = 0
                
                with torch.no_grad():
                    for i, batch in enumerate(val_dataloader):
                        total_loss, step_loss_dict = forward_and_compute_loss(
                            model, batch, device, warmup_loss, temp, is_training=False
                        )
                        
                        # Accumulate loss
                        val_loss += total_loss.item()
                        val_batch_count += 1
                        
                        # Log to wandb
                        wandb.log({f"val_{k}": v.item() for k, v in step_loss_dict.items()})
                
                # Calculate average validation loss
                avg_val_loss = val_loss / max(1, val_batch_count)
                wandb.log({"val_loss": avg_val_loss, "epoch": epoch + 1})
                logger.info(f"Epoch {epoch+1}/{epochs}, Val Loss: {avg_val_loss:.6f}")
                
                # Early stopping logic
                if avg_val_loss < best_loss:
                    best_loss = avg_val_loss
                    early_stop_count = 0
                    # Save best model
                    torch.save(model.state_dict(), f"{logger_name}/best_model.pth")
                    logger.info(f"New best model saved with validation loss: {best_loss:.6f}")
                else:
                    early_stop_count += 1
                    logger.info(f"Early stop count: {early_stop_count}/{early_stop}")
                
                # Trigger early stopping
                if early_stop_count >= early_stop:
                    logger.info(f"Early stopping triggered after {epoch+1} epochs")
                    break
        
        except Exception as e:
            logger.error(f"Error in epoch {epoch+1}: {e}")
            torch.save(model.state_dict(), f"{logger_name}/model_epoch_{epoch}_error.pth")
            raise e

    # Save final model
    torch.save(model.state_dict(), f"{logger_name}/final_model.pth")
    logger.info("Training completed")


def setup_logging(logger_name):
    """Setup logging configuration."""
    os.makedirs(logger_name, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{logger_name}/training.log"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("basic_train")


def main():
    """Main function."""
    # Setup environment
    os.environ["WANDB_MODE"] = "offline"
    dataset_name = sys.argv[-1] if len(sys.argv) > 1 else "hcp"
    
    # Configuration parameters
    logger_name = f'{dataset_name}_basic_ckpt'
    if dataset_name == 'hcp':
        short_times = [50, 100, 200, 300, 400, 500]
    else:
        short_times = [50, 100, 200]
    long_times = [1200]
    static_fc = False
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    epochs = 500
    val_epoch = 1
    early_stop = 10
    temp = 0.07
    
    # Set random seed
    set_seed(2025)
    
    # Setup logging
    logger = setup_logging(logger_name)
    
    # Initialize wandb
    wandb.init(project=f"{dataset_name}-basic-model", name=logger_name)
    
    # Load data (placeholder - adjust paths as needed)
    print("Loading data...")
    # Note: You would need to provide actual data paths and loading logic here
    with open('/data100/home/ghost/Project/pretrain_mode2/train_sub_dict.pkl', 'rb') as f:
        train_sub_dict = pickle.load(f)
    with open('/data100/home/ghost/Project/pretrain_mode2/val_sub_dict.pkl', 'rb') as f:
        val_sub_dict = pickle.load(f)
    with open('/data100/home/ghost/Project/pretrain_mode2/normal_data.pkl', 'rb') as f:
        normal_data = pickle.load(f)
    
    # 准备数据集
    hcp_train_sub_dict = {dataset_name: train_sub_dict[dataset_name]}
    hcp_val_sub_dict = {dataset_name: val_sub_dict[dataset_name]}
    
    train_dataset = FCDataset(
        hcp_train_sub_dict, short_times, long_times, static_fc, 
        task_filters=None
    )
    val_dataset = FCDataset(
        hcp_val_sub_dict, short_times, long_times, static_fc, 
        task_filters=None
    )

    # 创建数据加载器
    train_dataloader = DataLoader(
        train_dataset, batch_size=4096, shuffle=True, 
        num_workers=4, collate_fn=custom_collate
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=4096, shuffle=False, 
        num_workers=4, collate_fn=custom_collate
    )


    # Initialize models
    layers = [271, 512, 256, 128, 64]
    contrastive_model = BasicCNN(layers, 271, 1, 'layer', 'elu', 0.3, True)
    downstream_model = DownStream(271*64+2048, 1024)
    rebuild_model = Rebuild(271*64+2048, 36585)
    
    model = UnifiedModel(contrastive_model, downstream_model, rebuild_model).to(device)
    
    # Apply weight initialization
    model.apply(init_weights)
    
    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4, weight_decay=1e-4, eps=1e-8
    )
    
    # Create dummy dataloaders (replace with actual data)
    print("Creating data loaders...")
    # Note: You would need to create actual dataloaders here
    
    print(f"Starting training for {dataset_name}")
    try:
        # Note: Replace with actual dataloaders
        train_model(
            model, train_dataloader, val_dataloader, optimizer, device,
            logger_name, logger, epochs, val_epoch, early_stop, temp
        )
        print("Training setup complete. Add actual data loading and training loop.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()