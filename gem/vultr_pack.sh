#!/bin/bash
echo "Packaging NeuroTrack Code for Vultr..."

# Create clean zip
rm -f neurotrack_vultr.zip
zip -r neurotrack_vultr.zip gem/ -x "gem/outputs/*" "gem/__pycache__/*" "gem/.DS_Store"

echo "Created neurotrack_vultr.zip"
echo ""
echo "INSTRUCTIONS:"
echo "1. Upload Code: scp neurotrack_vultr.zip root@<IP>:~/"
echo "2. Upload Data: scp -r \"../[Public] Dataset + Challenge Statement/Dataset\" root@<IP>:~/dataset"
echo "3. SSH and Install: ssh root@<IP>"
echo "   unzip neurotrack_vultr.zip"
echo "   pip install -r gem/requirements.txt"
echo "   python3 gem/train_x.py"
