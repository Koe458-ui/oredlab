# Windows training setup

Run these commands in **Command Prompt (CMD)** and keep the same window open through training. Replace `YOUR_...` placeholders with your own values, using local `.cmd` files for your private settings.

## 1. Check Python 3.11 or 3.12

```cmd
python --version
```

## 2. Get the repository

**First-time setup**

```cmd
git clone https://github.com/Koe458-ui/oredlab.git
cd oredlab
```

**Existing checkout, from the repository root**

```cmd
git pull
```

## 3. Set up the environment

```cmd
cd ored\model
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Install PyTorch for an NVIDIA GPU

```cmd
python -m pip uninstall -y torch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## 5. Check the GPU and probe batch sizes

```cmd
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
python scripts/pretrain.py --describe
python scripts/pretrain.py --probe-batch-size --set training.device=cuda
```

## 6. Load your private settings

```cmd
call "YOUR_PRIVATE_SETUP_CMD_PATH"
```

## 7. Download an existing checkpoint (optional)

```cmd
python scripts/checkpoints.py list
python scripts/checkpoints.py pull checkpoints/ored250m/best.pt --kind best --run-name ored250m
```

## 8. Inspect and download the training data

```cmd
python scripts/corpus.py r2-list --prefix "YOUR_PREFIX"
python scripts/corpus.py r2-inspect "YOUR_FIRST_INPUT"
python scripts/corpus.py r2-inspect "YOUR_SECOND_INPUT" --head-mb 1
python scripts/corpus.py r2-fetch --prefix "YOUR_PREFIX" --out "YOUR_LOCAL_DATA_DIR"
```

## 9. Build and publish token shards

```cmd
python scripts/corpus.py train-tokenizer --input "YOUR_LOCAL_DATA_DIR" --text-field "YOUR_FIELD" --text-delimiter "YOUR_DELIMITER" --vocab-size 16384 --name ored250m --version v1 --out "YOUR_TOKENIZER_PATH"
python scripts/corpus.py build-shards --input "YOUR_LOCAL_DATA_DIR" --text-field "YOUR_FIELD" --text-delimiter "YOUR_DELIMITER" --tokenizer "YOUR_TOKENIZER_PATH" --name "YOUR_DATASET_NAME" --version "YOUR_DATASET_VERSION" --out "YOUR_SHARD_DIR"
```

```cmd
call "YOUR_PRIVATE_PUBLISH_CMD_PATH"
python scripts/corpus.py publish --dir "YOUR_SHARD_DIR" --name "YOUR_DATASET_NAME" --version "YOUR_DATASET_VERSION"
```

## 10. Train on your GPU using the dataset and tokenizer in your training config

```cmd
call "YOUR_PRIVATE_TRAINING_CMD_PATH"
python scripts/pretrain.py --set training.device=cuda
```

## 11. Upload and verify the checkpoint

```cmd
python scripts/checkpoints.py push checkpoints/ored250m/best.pt --kind best --run-name ored250m
python scripts/checkpoints.py list
```
