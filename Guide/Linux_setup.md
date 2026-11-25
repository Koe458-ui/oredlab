## Set up for linux

# Linux training setup

Run the commands in order in one Bash terminal. Replace each `YOUR_...` placeholder with your own value, and use your private environment files for credentials.

## 1. Check Python 3.11 or 3.12

```bash
python3 --version
```

## 2. Get the repository

**First-time setup**

```bash
git clone https://github.com/Koe458-ui/oredlab.git
cd oredlab
```

**Existing checkout, from the repository root**

```bash
git pull
```

## 3. Set up the environment

```bash
cd ored/model
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Install GPU-enabled PyTorch

```bash
python -m pip uninstall -y torch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## 5. Check the GPU

```bash
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
python scripts/pretrain.py --describe
python scripts/pretrain.py --probe-batch-size --set training.device=cuda
```

## 6. Load your private settings

```bash
set -a
source 'YOUR_PRIVATE_SETUP_ENV_PATH'
set +a
```

## 7. Download an existing checkpoint (optional)

```bash
python scripts/checkpoints.py list
python scripts/checkpoints.py pull checkpoints/ored250m/best.pt --kind best --run-name ored250m
```

## 8. Inspect and download the training data

```bash
python scripts/corpus.py r2-list --prefix 'YOUR_PREFIX'
python scripts/corpus.py r2-inspect 'YOUR_FIRST_INPUT'
python scripts/corpus.py r2-inspect 'YOUR_SECOND_INPUT' --head-mb 1
python scripts/corpus.py r2-fetch --prefix 'YOUR_PREFIX' --out 'YOUR_LOCAL_DATA_DIR'
```

## 9. Build and publish token shards

```bash
python scripts/corpus.py train-tokenizer --input 'YOUR_LOCAL_DATA_DIR' --text-field 'YOUR_FIELD' --text-delimiter 'YOUR_DELIMITER' --vocab-size 16384 --name ored250m --version v1 --out 'YOUR_TOKENIZER_PATH'
python scripts/corpus.py build-shards --input 'YOUR_LOCAL_DATA_DIR' --text-field 'YOUR_FIELD' --text-delimiter 'YOUR_DELIMITER' --tokenizer 'YOUR_TOKENIZER_PATH' --name 'YOUR_DATASET_NAME' --version 'YOUR_DATASET_VERSION' --out 'YOUR_SHARD_DIR'
```

```bash
set -a
source 'YOUR_PRIVATE_PUBLISH_ENV_PATH'
set +a
python scripts/corpus.py publish --dir 'YOUR_SHARD_DIR' --name 'YOUR_DATASET_NAME' --version 'YOUR_DATASET_VERSION'
```

## 10. Train with the dataset and tokenizer selected in your training config

```bash
set -a
source 'YOUR_PRIVATE_TRAINING_ENV_PATH'
set +a
python scripts/pretrain.py --set training.device=cuda
```

## 11. Upload and verify the checkpoint

```bash
python scripts/checkpoints.py push checkpoints/ored250m/best.pt --kind best --run-name ored250m
python scripts/checkpoints.py list
```
