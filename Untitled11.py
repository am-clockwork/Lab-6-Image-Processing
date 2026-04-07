#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from skimage.transform import resize
from numpy.fft import fft2, ifft2, ifftshift

#Load and resize image
image = data.camera()
image = resize(image, (256, 256))
M, N = image.shape

#Define sobel filters
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]])

#Padding and centering function
def center_embed_kernel(kernel, shape):
    padded = np.zeros(shape)
    kh, kw = kernel.shape
    ph, pw = shape
    # Find center coordinates
    cy, cx = ph // 2, pw // 2
    # Insert kernel centered at the image center
    padded[cy - kh//2:cy - kh//2 + kh, cx - kw//2:cx - kw//2 + kw] = kernel
    # Shift before FFT to place (0,0) at top-left
    return fft2(ifftshift(padded))

#Compute FFT of image
F_image = fft2(image)

#FFT of centered Sobel filters
H_x = center_embed_kernel(sobel_x, (M, N))
H_y = center_embed_kernel(sobel_y, (M, N))

#Multiply in the frequency domain
G_x = F_image * H_x
G_y = F_image * H_y

#Inverse FFT to get spatial results
res_x = ifft2(G_x).real
res_y = ifft2(G_y).real

#Compute Magnitude (Total Sobel Edge Detection)
sobel_combined = np.sqrt(res_x**2 + res_y**2)

#Plot results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(res_x, cmap='gray')
plt.title('Sobel X (Frequency Domain)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(sobel_combined, cmap='gray')
plt.title('Sobel Magnitude (Combined)')
plt.axis('off')

plt.tight_layout()
plt.show()


# In[ ]:




