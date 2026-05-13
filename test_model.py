import torch
from video_super_resolution_1080p import VideoSuperResolution1080p

# Test model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VideoSuperResolution1080p().to(device)

# Create dummy input (batch_size=1, 3 channels, 360x360)
x = torch.randn(1, 3, 360, 360).to(device)

# Forward pass
with torch.no_grad():
    output = model(x)

print(f"Input shape:  {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Expected output shape: torch.Size([1, 3, 1080, 1080])")

if output.shape == torch.Size([1, 3, 1080, 1080]):
    print("✓ Model output shape is CORRECT!")
else:
    print("✗ Model output shape is WRONG!")
    
# Check value range
print(f"\nOutput value range: [{output.min():.4f}, {output.max():.4f}]")
print(f"Expected range: [0.0, 1.0]")

if output.min() >= 0 and output.max() <= 1:
    print("✓ Output values are in correct range!")
else:
    print("✗ Output values are out of range!")
