#!/bin/bash
# Script to start TensorBoard for different model variants on different ports
# Usage: ./scripts/start_tensorboards.sh

echo "Starting TensorBoard instances for all model variants..."
echo "=============================================="

# Note: Not killing existing TensorBoard on 6006 to preserve baseline monitoring

# Check if port 6006 is already in use
if lsof -Pi :6006 -sTCP:LISTEN -t >/dev/null 2>&1 ; then
    echo "Port 6006 already in use (64 tokens baseline)"
    echo "  ✓ 64 tokens: http://localhost:6006 (already running)"
else
    # Start TensorBoard for 64 tokens (baseline) on port 6006
    echo "Starting TensorBoard for 64 tokens on port 6006..."
    tensorboard --logdir runs/textok-flickr --port 6006 --bind_all > /dev/null 2>&1 &
    echo "  ✓ 64 tokens: http://localhost:6006"
fi

# Kill only tensorboards on ports 6007 and 6008 if they exist
lsof -ti:6007 | xargs kill -9 2>/dev/null
lsof -ti:6008 | xargs kill -9 2>/dev/null
sleep 1

# Start TensorBoard for 256 tokens on port 6007
echo "Starting TensorBoard for 256 tokens on port 6007..."
tensorboard --logdir runs/flickr_256tok --port 6007 --bind_all > /dev/null 2>&1 &
echo "  ✓ 256 tokens: http://localhost:6007"

# Start TensorBoard for 128 tokens on port 6008
echo "Starting TensorBoard for 128 tokens on port 6008..."
tensorboard --logdir runs/flickr_128tok --port 6008 --bind_all > /dev/null 2>&1 &
echo "  ✓ 128 tokens: http://localhost:6008"

echo "Starting TensorBoard for 256 tokens on port 6009..."
tensorboard --logdir runs/flickr_64tok_mae --port 6009 --bind_all > /dev/null 2>&1 &
echo "  ✓ 256 tokens: http://localhost:6009"

echo "Starting TensorBoard for 256 tokens on port 6009..."
tensorboard --logdir runs/flickr_64tok_beit --port 6010 --bind_all > /dev/null 2>&1 &
echo "  ✓ 256 tokens: http://localhost:6009"

echo ""
echo "=============================================="
echo "All TensorBoard instances started!"
echo ""
echo "Access them at:"
echo "  - 64 tokens (baseline): http://localhost:6006"
echo "  - 256 tokens:           http://localhost:6007"
echo "  - 128 tokens:           http://localhost:6008"
echo ""
echo "To stop all TensorBoard instances: pkill -f tensorboard"
