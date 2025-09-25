"""
Advanced training script for the PIFC framework.

This script implements the advanced training pipeline including:
- Multi-view contrastive learning with global mean loss
- Structure preservation loss
- Behavior prediction with dataset-specific regression heads  
- Dynamic loss weighting and warmup scheduling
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
sys.path.append('../../pifc_train')
from pifc.models import BasicCNN, DownStream, Rebuild, UnifiedModel
from pifc.losses import (NTXentLoss, pearson_loss, pearson_loss_batch_dim1, 
                        masked_mse_loss, global_mean_loss, structure_loss, WarmupDynamicLoss)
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


def get_checkpoint_path(dataset_name, base_path='/data100/home/ghost/Project/pifc_train/checkpoints/basic'):
    """Get checkpoint path for pretrained basic model."""
    return os.path.join(base_path, f'{dataset_name}_basic_ckpt', 'best_model.pth')


def init_weights(m):
    """Initialize model weights."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def check_gradients(named_parameters):
    """Check for NaN or Inf gradients."""
    has_nan = False
    for name, param in named_parameters:
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"NaN gradient in {name}")
                has_nan = True
            if torch.isinf(param.grad).any():
                print(f"Inf gradient in {name}")
                has_nan = True
    return has_nan


def forward_and_compute_loss(model, batch, device, warmup_loss, temp=0.07, 
                           dataset_regress_model_dict=None, stand_scaler=None, 
                           is_training=True, global_mu=None):
    """Forward pass and loss computation with advanced loss components."""
    try:
        # Process input data
        view1 = torch.from_numpy(np.vstack(batch['short_fc'])).float().to(device)
        view2 = torch.from_numpy(np.vstack(batch['long_fc'])).float().to(device)
        age = torch.from_numpy(np.vstack(batch['age'])).float().to(device)
        age = (age - age.min()) / (age.max() - age.min())  # Normalize age
        gender = torch.from_numpy(np.vstack(batch['gender'])).float().to(device)
        static_fc = torch.from_numpy(np.vstack(batch['static_fc'])).float().to(device)
        datasets = np.asarray(batch['dataset'])
        behavs = np.asarray(batch['behavior'])
        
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
            
            # Age prediction loss with dynamic weighting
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
            
            # Structure preservation loss
            combined_features = (features1 + features2) / 2
            step_loss_dict['structure_loss'] = structure_loss(combined_features, static_fc)
            
            # Global mean loss
            g_loss1, updated_global_mu = global_mean_loss(
                features1, global_mu, scale_factor=1, target_similarity=1
            )
            g_loss2, updated_global_mu = global_mean_loss(
                features2, updated_global_mu, scale_factor=1, target_similarity=1
            )
            step_loss_dict['global_mean_loss'] = g_loss1 + g_loss2
            
            # Extract shared embeddings for behavior prediction
            features11 = model.downstream.share_embedding(model.encoder.features(view1))
            features22 = model.downstream.share_embedding(model.encoder.features(view2))
            
            # Dataset-specific behavior prediction loss
            dataset_loss = 0.0
            if dataset_regress_model_dict and stand_scaler:
                for select_dataset in np.unique(datasets):
                    dataset_index = np.where(datasets == select_dataset)[0]
                    dataset_behavs = np.vstack(behavs[dataset_index])
                    
                    # Normalize behaviors using dataset-specific statistics
                    select_mean = stand_scaler['dataset'][select_dataset]['mean']
                    select_std = stand_scaler['dataset'][select_dataset]['std']
                    dataset_behavs = (dataset_behavs - select_mean) / select_std
                    dataset_behavs = torch.from_numpy(dataset_behavs).float().to(device)
                    
                    # Predict behaviors
                    predict_behavs11 = dataset_regress_model_dict[select_dataset](
                        features11[dataset_index]
                    )
                    predict_behavs22 = dataset_regress_model_dict[select_dataset](
                        features22[dataset_index]
                    )
                    
                    # Calculate behavior prediction loss
                    behav_loss = warmup_loss(
                        pearson_loss_batch_dim1(predict_behavs11, dataset_behavs),
                        masked_mse_loss(predict_behavs11, dataset_behavs)
                    ) + warmup_loss(
                        pearson_loss_batch_dim1(predict_behavs22, dataset_behavs),
                        masked_mse_loss(predict_behavs22, dataset_behavs)
                    )
                    dataset_loss += behav_loss
                
                dataset_loss = dataset_loss / len(np.unique(datasets))
            
            step_loss_dict['behav_loss'] = dataset_loss
            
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
                'contrastive_loss': 1.0,
                'behav_loss': 1.0,
                'global_mean_loss': 1.0,
                'structure_loss': 1.0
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
            
            return total_loss, step_loss_dict, updated_global_mu
            
    except Exception as e:
        print(f"Error in forward pass: {str(e)}")
        raise e


def train_model(model, train_dataloader, val_dataloader, optimizer, device, 
                logger_name, logger, dataset_regress_model_dict, stand_scaler, 
                epochs=500, val_epoch=1, early_stop=10, temp=0.07):
    """Main training function with advanced features."""
    # Early stopping variables
    best_loss = float('inf')
    early_stop_count = 0
    warmup_loss = WarmupDynamicLoss(warmup_epochs=10, max_lambda=0.5, temp=0.1, device=device)
    
    # Global mean initialization
    global_mu = torch.zeros(2048).to(device)
    
    # Training loop
    for epoch in range(epochs):
        warmup_loss.set_epoch(epoch)
        try:
            # Training phase
            model.train()
            for k, v in dataset_regress_model_dict.items():
                v.train()
            train_loss = 0
            batch_count = 0
            
            for i, batch in enumerate(train_dataloader):
                optimizer.zero_grad()
                
                total_loss, step_loss_dict, global_mu = forward_and_compute_loss(
                    model, batch, device, warmup_loss, temp, 
                    dataset_regress_model_dict, stand_scaler, 
                    is_training=True, global_mu=global_mu
                )
                
                # Backward pass
                total_loss.backward()
                
                # Check gradients
                if check_gradients(model.named_parameters()):
                    logger.error("NaN/Inf gradients found in model")
                    continue
                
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
                for k, v in dataset_regress_model_dict.items():
                    v.eval()
                val_loss = 0
                val_batch_count = 0
                
                with torch.no_grad():
                    for i, batch in enumerate(val_dataloader):
                        total_loss, step_loss_dict, val_global_mu = forward_and_compute_loss(
                            model, batch, device, warmup_loss, temp,
                            dataset_regress_model_dict, stand_scaler,
                            is_training=False, global_mu=global_mu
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
                    
                    # Save best models
                    torch.save(model.state_dict(), f"{logger_name}/best_model.pth")
                    logger.info(f"New best model saved with validation loss: {best_loss:.6f}")
                    
                    # Save dataset-specific regression models
                    for k, v in dataset_regress_model_dict.items():
                        torch.save(v.state_dict(), f"{logger_name}/{k}_best_model.pth")
                    
                    # Save global mean
                    np.save(f"{logger_name}/global_best_mu.npy", global_mu.cpu().numpy())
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

    # Save final models
    torch.save(model.state_dict(), f"{logger_name}/final_model.pth")
    logger.info("Training completed")
    
    for k, v in dataset_regress_model_dict.items():
        torch.save(v.state_dict(), f"{logger_name}/{k}_model.pth")
    
    np.save(f"{logger_name}/global_mu.npy", global_mu.cpu().numpy())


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
    return logging.getLogger("advanced_train")


def main():
    """Main function."""
    # Setup environment
    os.environ["WANDB_MODE"] = "offline"
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "hcp"
    
    # Configuration parameters
    logger_name = f'{dataset_name}_advanced_ckpt'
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
    wandb.init(project=f"{dataset_name}-advanced-model", name=logger_name)
    
    # Load data (placeholder - adjust paths as needed)
    print("Loading data and normalization statistics...")
    # Note: You would need to provide actual data paths and loading logic here
    
    # Initialize main model
    layers = [271, 512, 256, 128, 64]
    contrastive_model = BasicCNN(layers, 271, 1, 'layer', 'elu', 0.3, True)
    downstream_model = DownStream(271*64+2048, 1024)
    rebuild_model = Rebuild(271*64+2048, 36585)
    
    model = UnifiedModel(contrastive_model, downstream_model, rebuild_model).to(device)
    
    # Load pretrained weights from basic training
    try:
        checkpoint_path = get_checkpoint_path(dataset_name)
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        print(f"Loaded pretrained model from {checkpoint_path}")
    except FileNotFoundError:
        print("No pretrained model found, training from scratch")
        model.apply(init_weights)
    
    # Enable gradients for all parameters
    for param in model.parameters():
        param.requires_grad = True
    
    # Initialize dataset-specific regression models
    dataset_regress_model_dict = {}
    # Note: This should be configured based on your behavior data dimensions
    # Example: dataset_regress_model_dict[dataset_name] = nn.Sequential(nn.Linear(1024, behavior_dim)).to(device)
    
    # Create optimizer for all parameters
    model_parameters = list(model.parameters())
    for regress_model in dataset_regress_model_dict.values():
        model_parameters += list(regress_model.parameters())
    
    optimizer = torch.optim.Adam(
        model_parameters, lr=1e-4, weight_decay=1e-4, eps=1e-8
    )
    
    print(f"Starting advanced training for {dataset_name}")
    try:
        # Note: Replace with actual dataloaders and normalization data
        # train_model(
        #     model, train_dataloader, val_dataloader, optimizer, device,
        #     logger_name, logger, dataset_regress_model_dict, normal_data,
        #     epochs, val_epoch, early_stop, temp
        # )
        print("Advanced training setup complete. Add actual data loading and training loop.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()