import matplotlib.pyplot as plt
import numpy as np

# ===== Learning curves: ViT-Tiny vs DeiT-Tiny (distill) =====
epochs = np.arange(1, 6)

# ViT
vit_train_loss = [3.7571, 3.2128, 2.9706, 2.7876, 2.6285]
vit_val_loss   = [3.3953, 3.0439, 2.8384, 2.6600, 2.5370]
vit_train_acc  = [12.96, 22.68, 27.49, 31.36, 34.42]
vit_val_acc    = [18.12, 26.38, 30.46, 33.16, 36.06]

# DeiT (distill)
deit_train_loss = [1.9535, 1.6710, 1.5361, 1.4373, 1.3573]
deit_val_loss   = [3.3977, 3.0709, 2.8178, 2.6460, 2.5046]
deit_train_acc  = [12.40, 22.42, 27.56, 31.46, 34.97]
deit_val_acc    = [19.32, 25.30, 30.88, 33.94, 37.10]

# ---------- Plot 1: Accuracy ----------
plt.figure()
plt.grid(True)

plt.plot(epochs, vit_train_acc,  marker='o', linewidth=2, label='ViT Train')
plt.plot(epochs, vit_val_acc,    marker='o', linestyle='--', linewidth=2, label='ViT Val')
plt.plot(epochs, deit_train_acc, marker='s', linewidth=2, label='DeiT Train')
plt.plot(epochs, deit_val_acc,   marker='s', linestyle='--', linewidth=2, label='DeiT Val')

plt.xlabel('Epoch')
plt.ylabel('Best Accuracy (%)')
plt.title('Best Accuracy vs Epoch (ImageNet-100)')
plt.xticks(epochs)
plt.xlim(1, 5)
plt.legend(loc='lower right')

plt.savefig('acc_curves_vit_vs_deit.png', dpi=300, bbox_inches='tight')
plt.close()

# ---------- Plot 2: Loss ----------
plt.figure()
plt.grid(True)

plt.plot(epochs, vit_train_loss,  marker='o', linewidth=2, label='ViT Train')
plt.plot(epochs, vit_val_loss,    marker='o', linestyle='--', linewidth=2, label='ViT Val')
plt.plot(epochs, deit_train_loss, marker='s', linewidth=2, label='DeiT Train')
plt.plot(epochs, deit_val_loss,   marker='s', linestyle='--', linewidth=2, label='DeiT Val')

plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss vs Epoch (ImageNet-100)')
plt.xticks(epochs)
plt.xlim(1, 5)
plt.legend(loc='upper right')

plt.savefig('loss_curves_vit_vs_deit.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved: acc_curves_vit_vs_deit.png and loss_curves_vit_vs_deit.png")
