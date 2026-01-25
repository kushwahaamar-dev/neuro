#!/bin/bash
# Run this LOCALLY to prepare files for upload to Vultr

set -e

cd /Users/amar/Codes/Neurotrack

echo "=========================================="
echo "  Preparing files for Vultr upload"
echo "=========================================="

# Create tarball with code and data
echo "[1/3] Creating tarball (this may take a minute)..."

tar -czvf neurotrack_data.tar.gz \
    opus/ \
    gem/ \
    "[Public] Dataset + Challenge Statement/" \
    setup_vultr.sh

echo ""
echo "[2/3] Tarball created: neurotrack_data.tar.gz"
ls -lh neurotrack_data.tar.gz

echo ""
echo "[3/3] Ready to upload!"
echo ""
echo "=========================================="
echo "  Upload Command (run after server is ready):"
echo "=========================================="
echo ""
echo "  scp neurotrack_data.tar.gz root@YOUR_VULTR_IP:~/"
echo ""
echo "  Replace YOUR_VULTR_IP with your server's IP address"
echo ""
