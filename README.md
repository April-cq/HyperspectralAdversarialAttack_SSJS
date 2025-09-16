## Requirements
- Python 3.8.20
- PyTorch 1.12.1
- NumPy 1.24.1
- Scikit-learn 1.3.2
- Matplotlib 3.7.5

## Training

Train models on hyperspectral datasets with a flexible CLI. Example commands and common options are provided below.
Train `SSFTTnet` on the Indian Pines dataset:
```bash
python train.py \
  --dataset IN \
  --model SSFTTnet \
  --epochs 200 \
  --batch_size 32 \
  --lr 1e-4 \
  --weight_decay 1e-4 \
  --step_size 50 \
  --gamma 0.9 \
  --checkpoint_dir ./models/IN_model/ \
  --result_file ./results/IN_SSFTTnet_results.txt \
  --seed 120
```



## Attack

Run adversarial attack experiments with the attack runner script (attack_test.py). Below are ready-to-run exampless.
```bash
python attack_test.py \
  --dataset HU \
  --batch_size 32 \
  --source_model HiT \
  --black_model spectralFormer \
  --eps 0.03 \
  --iterations 10 \
  --ensemble_N 10 \
  --momentum 1.0 \
  --drop_prob 0.01 \
  --kernel_size 3 \
  --seed 120
```
