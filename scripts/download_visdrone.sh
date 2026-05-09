#!/bin/bash
mkdir -p datasets
cd datasets
echo "Downloading VisDrone dataset using Ultralytics utility..."
python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('VisDrone.yaml')"
echo "Download complete."
