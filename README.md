## Running Tasks on Google Colab

This section explains how to run 
- The four **custom tasks** you implemented for the assignment.

You can copy–paste these cells into a Colab notebook.

### 1. Run your four custom assignment tasks 

If you want to run the **four new tasks you added for the assignment**, use your own minimal repo:

```python
## Cell 1 – clone your assignment repo and install deps
!git clone https://github.com/yuktapramodpadgaonkar-lgtm/cmpe-258-assignment1.git
%cd cmpe-258-assignment1
!pip install torch torchvision torchaudio scikit-learn
```

Then run each custom task:

```python
## Custom Task 1 – Diabetes MLP (new dataset)
!python MLtasks/tasks/custom_lvl1_diabetes_mlp/task.py

## Custom Task 2 – MLP with AdamW + CosineAnnealingLR (new optimizer + scheduler)
!python MLtasks/tasks/custom_lvl2_adamw_scheduler/task.py

## Custom Task 3 – MLP with Early Stopping (new training feature)
!python MLtasks/tasks/custom_lvl3_early_stopping/task.py

## Custom Task 4 – MLP with Gradient Clipping + Weight Decay (new training features)
!python MLtasks/tasks/custom_lvl4_gradient_clipping/task.py
```

Each script:
- Trains a PyTorch model,
- Evaluates on train and validation splits,
- Prints metrics (MSE, R2, etc.),
- Enforces quality thresholds,
- Exits with `sys.exit(0)` on success or non-zero on failure (self-verifiable as required by the assignment).

