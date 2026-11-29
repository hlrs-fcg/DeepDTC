import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import os

def evaluate_model(model, data_loader, device):
    model.eval()
    criterion = nn.MSELoss()
    total_loss = 0.0

    with torch.no_grad():
        for images, targets in data_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

    return total_loss / len(data_loader)


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=10,
    lr=0.001,
    save_path=None,
    val_interval=10,
    log_file="training_log.txt"
):
    #train on GPU if possible, otherwise use CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Using device:", device)

    if torch.cuda.is_available():
        print("GPU name:", torch.cuda.get_device_name(0))
        print("GPU count:", torch.cuda.device_count())

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        patience=2, 
        factor=0.5,
        threshold=1e-4,
        min_lr=1e-6
    )
    #add variables to trtack best val loss and epoch.
    best_val_loss = float("inf")
    best_epoch = -1
    #add paths for best and last model.
    best_model_path = None
    last_model_path = None
    if save_path is not None:
        run_dir = os.path.dirname(save_path)
        best_model_path = os.path.join(run_dir, "best_model.pth")
        last_model_path = os.path.join(run_dir, "last_model.pth")

    #define history variables for logging and evaluation
    train_loss_history = []
    val_loss_history = []
    val_epoch_history = []
    lr_history = []
    final_train_loss = None
    final_val_loss = None

    with open(log_file, "a") as log:
        log.write(f"\n\nTraining started: {datetime.now()}\n")
        log.write(f"{'-'*40}\n")
        log.write(f"Epochs: {num_epochs}, LR: {lr}, Eval every: {val_interval}\n")

        for epoch in range(num_epochs):
            model.train()
            total_loss = 0.0
            for batch_idx, (images, targets) in enumerate(train_loader, start=1):
                images, targets = images.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            #add calculation of average train loss and logging
            avg_train_loss = total_loss / len(train_loader)
            final_train_loss = avg_train_loss
            train_loss_history.append(float(avg_train_loss))
            lr_history.append(float(optimizer.param_groups[0]["lr"]))
            log_msg = f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}"

            if (epoch + 1) % val_interval == 0:
                val_loss = evaluate_model(model, val_loader, device)
                final_val_loss = float(val_loss)
                val_loss_history.append(float(val_loss))
                val_epoch_history.append(epoch + 1)
                scheduler.step(val_loss)
                log_msg += f", Val Loss: {val_loss:.4f}"

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch + 1

                    if best_model_path is not None:
                        torch.save(model.state_dict(), best_model_path)

                    best_msg = f"[BEST] Epoch {epoch+1} | Val Loss: {val_loss:.4f}"
                    print(best_msg)
                    log.write(best_msg + "\n")
            print(log_msg, flush=True)
            log.write(log_msg + "\n")
            log.flush()
            
        #save last model to enable resuming training or for later analysis.
        if last_model_path is not None:
            torch.save(model.state_dict(), last_model_path)
            save_msg = f"Last model saved to: {last_model_path}"
            print(save_msg)
            log.write(save_msg + "\n")
        
        #print and log summary
        if best_epoch != -1:
            summary_msg = f"Best model at epoch {best_epoch} with Val Loss {best_val_loss:.4f}"
        else:
            summary_msg = "No validation run occurred, so no best_model.pth was created."
        print(summary_msg)
        log.write(summary_msg + "\n")

        log.write("Training complete!\n")
    
    return {
    "best_val_loss": None if best_epoch == -1 else float(best_val_loss),
    "best_epoch": None if best_epoch == -1 else int(best_epoch),
    "final_train_loss": None if final_train_loss is None else float(final_train_loss),
    "final_val_loss": None if final_val_loss is None else float(final_val_loss),
    "history": {
        "train_loss_per_epoch": train_loss_history,
        "val_loss_per_eval": val_loss_history,
        "val_eval_epochs": val_epoch_history,
        "lr_per_epoch": lr_history
    }
}
