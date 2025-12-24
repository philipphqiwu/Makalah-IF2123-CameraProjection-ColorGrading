import numpy as np
import cv2  

# Load image
img_bgr = cv2.imread("img/input/input.jpg").astype(np.float32) / 255.0
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

h, w, c = img_rgb.shape  

# Define 3x3 color matrices
M_cool = np.array([
    [1.05, -0.05,  0.00],  
    [-0.05, 1.10, -0.05],  
    [0.00, -0.10, 1.20],   
], dtype=np.float32)

M_warm = np.array([
    [1.15, -0.05, -0.05],
    [0.00,  1.05, -0.05],
    [-0.05, -0.05, 1.00],
], dtype=np.float32)

M_contrast = np.array([
    [1.20, -0.05, -0.05],
    [-0.05, 1.20, -0.05],
    [-0.05, -0.05, 1.20],
], dtype=np.float32)

M_bw = np.array([
    [0.299, 0.587, 0.114],
    [0.299, 0.587, 0.114],
    [0.299, 0.587, 0.114],
], dtype=np.float32)

M_green = np.array([
    [0.90, 0.10, 0.00],
    [0.10, 1.00, 0.10],
    [0.00, 0.10, 0.90],
], dtype=np.float32)


# Apply matrix to all pixels
def apply_color_matrix(img_rgb, M):
    flat = img_rgb.reshape(-1, 3)
    flat_out = flat @ M.T         
    flat_out = np.clip(flat_out, 0.0, 1.0)
    return flat_out.reshape(img_rgb.shape)

img_cool = apply_color_matrix(img_rgb, M_cool)
img_warm = apply_color_matrix(img_rgb, M_warm)
img_contrast = apply_color_matrix(img_rgb, M_contrast)
img_bw = apply_color_matrix(img_rgb, M_bw)
img_green = apply_color_matrix(img_rgb, M_green)


# Save result
out_cool_bgr = cv2.cvtColor((img_cool * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
out_warm_bgr = cv2.cvtColor((img_warm * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
out_contrast_bgr = cv2.cvtColor((img_contrast * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
out_bw_bgr = cv2.cvtColor((img_bw * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
out_green_bgr = cv2.cvtColor((img_green * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

cv2.imwrite("img/output/output_cool.jpg", out_cool_bgr)
cv2.imwrite("img/output/output_warm.jpg", out_warm_bgr)
cv2.imwrite("img/output/output_contrast.jpg", out_contrast_bgr)
cv2.imwrite("img/output/output_bw.jpg", out_bw_bgr)
cv2.imwrite("img/output/output_green.jpg", out_green_bgr)
