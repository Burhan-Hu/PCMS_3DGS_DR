#!/bin/bash

"""python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_01/Scene01 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/Scene01 \
    --eval --iterations 61000 --white_background 

python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_01/Scene04 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/curved_mirror_circle_01_Scene04 \
    --eval --iterations 61000 --white_background --no_graft

python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_02/Scene07 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/Scene07 \
    --eval --iterations 61000 --white_background 
    
python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_03/Scene11 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/Scene11 \
    --eval --iterations 61000 --white_background 

python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_03/Scene15 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/Scene15 \
    --eval --iterations 61000 --white_background """

python -u train.py \
    -s /home/visjiao/Downloads/ms-nerfacc/examples/data/curved_mirror_circle_04/Scene18 \
    -m /home/visjiao/Downloads/ms-nerfacc/PCMS_3DGS_DR/output/Scene18 \
    --eval --iterations 61000 --white_background 

python eval.py --model_path output/Scene01 --save_images
python eval.py --model_path output/Scene07 --save_images
python eval.py --model_path output/Scene11 --save_images
python eval.py --model_path output/Scene15 --save_images
python eval.py --model_path output/Scene18 --save_images

