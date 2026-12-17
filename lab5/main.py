import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt
from pyod.models.kpca import KPCA
from pyod.models.pca import PCA
from pyod.utils import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from numpy.random import default_rng

np.random.seed(42)
tf.random.set_seed(42)

# ex 1
# 1
X = np.random.multivariate_normal(mean=[5, 10, 2], cov = [[3, 2, 2], [2, 10, 1], [2, 1, 2]], size=500)
fig = plt.figure(figsize=(8, 10))
ax0 = fig.add_subplot(111, projection='3d')
sc = ax0.scatter(X[:, 0], X[:, 1], X[:, 2], c=X[:, 1], cmap='viridis')
ax0.set_xlabel('X1')
ax0.set_ylabel('X2')
ax0.set_zlabel('X3')
ax0.set_title('3D dataset (500 points)')
plt.tight_layout()
plt.savefig('imgs/ex1_3d_dataset.pdf', format='pdf')
#plt.show()

X_centered = X - np.mean(X, axis=0)
cov_sample = (X_centered.T @ X_centered) / X_centered.shape[0]

eigenvalues, eigenvectors = np.linalg.eigh(cov_sample)

sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvector_sorted = eigenvectors[:, sorted_idx]
eigenvalues_sorted = eigenvalues[sorted_idx]

explained_variance = eigenvalues_sorted / np.sum(eigenvalues_sorted)
cumulative_explained_variance = np.cumsum(explained_variance)

# 2
pcs = np.arange(1, len(eigenvalues_sorted) + 1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(pcs, explained_variance,  alpha = 0.65, label = 'Individual explained variance')
ax.step(pcs, cumulative_explained_variance, where='mid', color='red', linewidth=2, label='Cumulative explained variance')
ax.set_xticks(pcs)
ax.set_xticklabels([f'PC{i}' for i in pcs])
ax.set_title('Cumulative vs individual explained variance')
ax.legend()
plt.tight_layout()
plt.savefig('imgs/ex1_explained_variance.pdf', format='pdf')
#plt.show()

def plot_anomalies_3d(points, is_anomaly, title, filename):
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points[~is_anomaly, 0],points[~is_anomaly, 1], points[~is_anomaly, 2],c='blue', alpha=0.6, label='Normal')
    ax.scatter(points[is_anomaly, 0], points[is_anomaly, 1], points[is_anomaly, 2], c='red', s=45, label='Anomaly')
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('X3')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'imgs/{filename}.pdf', format='pdf')
    #plt.show()

# 3
X_proj = X_centered @ eigenvector_sorted
contamination = 0.1

for pc_idx, label, title in [(2, 'PC3 (3rd principal component)', 'pc3_anomalies'), (1, 'PC2 (2nd principal component)', 'pc2_anomalies')]:
    scores = np.abs(X_proj[:, pc_idx] - np.mean(X_proj[:, pc_idx]))
    threshold = np.quantile(scores, 1.0 - contamination)
    anomalies = scores >= threshold
    plot_anomalies_3d(X, anomalies, f'Anomalies by deviation on {label}', f'ex1_{title}')
    
# 4
X_norm = X_proj / np.sqrt(eigenvalues_sorted)
dist_scores = np.sum(X_norm ** 2, axis=1)
dist_threshold = np.quantile(dist_scores, 1.0 - contamination)
anomalies_dist = dist_scores >= dist_threshold
plot_anomalies_3d(X, anomalies_dist, 'Anomalies by normalized distance across all PCs', 'ex1_normalized_distance_anomalies')


# ex 2
mat = loadmat('data/shuttle.mat')
X = mat['X']
y = mat['y'].ravel()
y_true = (y == 1).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.4, random_state=42)
X_train_std, X_test_std = standardizer(X_train, X_test)
contamination = float(np.mean(y_train))
pca_model = PCA(contamination=contamination, random_state=42)
pca_model.fit(X_train_std)
exp_var = pca_model.explained_variance_
cum_var = np.cumsum(exp_var)
pc_indices = np.arange(1, len(exp_var) + 1)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(pc_indices, exp_var, alpha=0.65, label='Individual variance (explained_variance_)')
ax.step(pc_indices, cum_var, where='mid', color='red', linewidth=2, label='Cumulative Variance')
ax.set_xticks(pc_indices)
ax.set_xlabel('Principal component')
ax.set_ylabel('Variance')
ax.set_title('PCA individual and cumulative variance (Shuttle)')
ax.legend()
plt.tight_layout()
plt.savefig('imgs/ex2_pca_variance_shuttle.pdf', format='pdf')
# plt.show()

# 2
pca_train_pred = pca_model.labels_
pca_test_pred = pca_model.predict(X_test_std)

print(f'PCA Train balanced accuracy: {balanced_accuracy_score(y_train, pca_train_pred):.4f}')
print(f'PCA Test balanced accuracy:  {balanced_accuracy_score(y_test, pca_test_pred):.4f}')
sample_size = min(5000, X_train_std.shape[0])
rng = np.random.default_rng(42)
sample_idx = rng.choice(X_train_std.shape[0], size=sample_size, replace=False)
kpca_model = KPCA(contamination=contamination)
kpca_model.fit(X_train_std[sample_idx])

kpca_train_scores = kpca_model.decision_function(X_train_std)
kpca_train_pred = (kpca_train_scores >= kpca_model.threshold_).astype(int)
kpca_test_pred = kpca_model.predict(X_test_std)

print(f'KPCA Train balanced accuracy: {balanced_accuracy_score(y_train, kpca_train_pred):.4f}')
print(f'KPCA Test balanced accuracy:  {balanced_accuracy_score(y_test, kpca_test_pred):.4f}')

# ex 3
# 1
mat = loadmat('data/shuttle.mat')
X = mat['X'].astype(np.float32)
y = mat['y'].ravel()
y_true = (y == 1).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.5, random_state=42)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2
class Autoencoder(keras.Model):
    def __init__(self, input_dim: int = 9):
        super().__init__()
        self.encoder = keras.Sequential(
            [
                layers.Input(shape=(input_dim,)),
                layers.Dense(8, activation='relu'),
                layers.Dense(5, activation='relu'),
                layers.Dense(3, activation='relu'),
            ],
            name='encoder')
        self.decoder = keras.Sequential(
            [
                layers.Input(shape=(3,)),
                layers.Dense(5, activation='relu'),
                layers.Dense(8, activation='relu'),
                layers.Dense(input_dim, activation='sigmoid'),
            ], name='decoder')

    def call(self, inputs, training=False):
        latent = self.encoder(inputs, training=training)
        return self.decoder(latent, training=training)
model = Autoencoder(input_dim=X_train_scaled.shape[1])

# 3
model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train_scaled, X_train_scaled, epochs=100, batch_size=1024,validation_data=(X_test_scaled, X_test_scaled))
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train Loss (MSE)')
plt.plot(history.history['val_loss'], label='Validation loss (MSE)')
plt.xlabel('Epoch')
plt.ylabel('MSE loss')
plt.title('Autoencoder training vs. validation loss (Shuttle)')
plt.legend()
plt.tight_layout()
plt.savefig('imgs/ex3_autoencoder_loss.pdf', format='pdf')
#plt.show()

# 4
train_recon = model.predict(X_train_scaled, batch_size=1024, verbose=0)
test_recon = model.predict(X_test_scaled, batch_size=1024, verbose=0)
train_errors = np.mean(np.square(X_train_scaled - train_recon), axis=1)
test_errors = np.mean(np.square(X_test_scaled - test_recon), axis=1)
contamination = float(np.mean(y_true))
threshold = np.quantile(train_errors, 1.0 - contamination)

y_train_pred = (train_errors >= threshold).astype(int)
y_test_pred = (test_errors >= threshold).astype(int)

print(f'Contamination rate: {contamination:.4f}')
print(f'Quantile threshold:{threshold:.4f}')
print(f'Train balanced accuracy: {balanced_accuracy_score(y_train, y_train_pred):.4f}')
print(f'Test balanced accuracy: {balanced_accuracy_score(y_test, y_test_pred):.4f}')

# ex 4
# 1
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train.astype('float32') / 255.0)[..., np.newaxis]
x_test = (x_test.astype('float32') / 255.0)[..., np.newaxis]

noisy_train = tf.clip_by_value(x_train + 0.35 * tf.random.normal(tf.shape(x_train)), clip_value_min=0.0, clip_value_max=1.0).numpy()
noisy_test = tf.clip_by_value( x_test + 0.35 * tf.random.normal(tf.shape(x_test)), clip_value_min=0.0, clip_value_max=1.0).numpy()

# 2
class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
                layers.Input(shape=(28, 28, 1)),
                layers.Conv2D(8, (3, 3), activation='relu', strides=2, padding='same'),
                layers.Conv2D(4, (3, 3), activation='relu', strides=2, padding='same'),
            ],name='encoder' )
        self.decoder = keras.Sequential([
                layers.Input(shape=(7, 7, 4)),
                layers.Conv2DTranspose(4, (3, 3), activation='relu', strides=2, padding='same'),
                layers.Conv2DTranspose(8, (3, 3), activation='relu', strides=2, padding='same'),
                layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same'),
            ], name='decoder' )

    def call(self, inputs, training=False):
        latent = self.encoder(inputs, training=training)
        return self.decoder(latent, training=training)

def plot_comparison_grid(model, clean_test, noisy_test, title, filename):
    recon_clean = model.predict(clean_test[:5], verbose=0)
    recon_noisy = model.predict(noisy_test[:5], verbose=0)
    rows = [(clean_test[:5], 'Original'), (noisy_test[:5], 'Noisy'), (recon_clean, 'Recon (Original)'),(recon_noisy, 'Recon (Noisy)')]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    fig.suptitle(title, fontsize=13)
    for r_idx, (batch, row_label) in enumerate(rows):
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            ax.imshow(batch[c_idx, ..., 0], cmap='gray', vmin=0.0, vmax=1.0)
            ax.axis('off')
            if c_idx == 0:
                ax.set_title(row_label, loc='left', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'imgs/{filename}', format='pdf')
    #plt.show()

# 3
cae = ConvAutoencoder()
cae.compile(optimizer='adam', loss='mse')
cae.fit( x_train, x_train, epochs=10, batch_size=64, validation_data=(x_test, x_test), verbose=1)
train_recon = cae.predict(x_train, batch_size=256, verbose=0)
train_mse = np.mean(np.square(x_train - train_recon), axis=(1, 2, 3))
threshold = float(np.mean(train_mse) + np.std(train_mse))
test_clean_recon = cae.predict(x_test, batch_size=256, verbose=0)
test_clean_mse = np.mean(np.square(x_test - test_clean_recon), axis=(1, 2, 3))
pred_clean = (test_clean_mse > threshold).astype(int)
acc_clean = accuracy_score(np.zeros(len(x_test), dtype=int), pred_clean)

test_noisy_recon = cae.predict(noisy_test, batch_size=256, verbose=0)
test_noisy_mse = np.mean(np.square(noisy_test - test_noisy_recon), axis=(1, 2, 3))
pred_noisy = (test_noisy_mse > threshold).astype(int)
acc_noisy = accuracy_score(np.ones(len(noisy_test), dtype=int), pred_noisy)

print(f'Threshold (mean + std): {threshold:.6f}')
print(f'Original test accuracy: {acc_clean:.4f}')
print(f'Noisy test accuracy: {acc_noisy:.4f}')
# 4
plot_comparison_grid(cae, x_test, noisy_test, 'Convolutional autoencoder - 5 test samples', 'ex4_conv_autoencoder_grid.pdf')
# 5
dae = ConvAutoencoder()
dae.compile(optimizer='adam', loss='mse')
dae.fit( noisy_train, x_train, epochs=10, batch_size=64, validation_data=(noisy_test, x_test))
plot_comparison_grid(dae, x_test, noisy_test, 'Denoising autoencoder - 5 test samples', 'ex4_denoising_autoencoder.pdf')