#!/bin/bash
# Image features of the landing (pretrained ResNet-50) + BiGRU with joints + image. One CPU job, no GPU needed.
#   bash slurm/img_land.sh
cd ~/csci2470-skating-underrotation
source slurm/env.sh
# get the ImageNet weights on the login node (the job itself may have no internet)
python -c "import torchvision; torchvision.models.resnet50(weights='IMAGENET1K_V2'); print('weights ok')" || exit 1
sbatch -p batch -c 16 --mem=48G -t 8:00:00 -J img_land -o logs/%x_%j.out --wrap "set -e; source slurm/env.sh; \
python scripts/data/extract_img_landing.py --save_examples results/img/examples; python scripts/models/bigru_img.py"
