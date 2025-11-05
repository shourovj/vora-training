command to download pretrtaining data
```
apt-get install git-lfs
git-lfs install
cd {raw_data_dir}
git clone https://huggingface.co/datasets/Hon-Wong/VoRA-Recap-29M
git clone https://huggingface.co/datasets/Hon-Wong/VoRA-Recap-GLDv2-1.4M
git clone https://huggingface.co/datasets/Hon-Wong/VoRA-TextQA-Mixed

```


convert parquet to json
```
python3 tools/parquet2json.py --dataset_dir=./raw_pretraining_data/VoRA-Recap-GLDv2-1.4M --save_dir=pretraining_data/VoRA-Recap-GLDv2-1.4M

```

command to run training:::
```
deepspeed --master_port=20000 train/train.py configs/pretrain_I30M_T6M.yaml
```

For Evaluation:
```
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval
cd lmms-eval
pip3 install -e .

```


command to run the evaluation ------------
Evaluate paper model
```
export HF_TOKEN={your_hf_token}
python3 -m accelerate.commands.launch --num_processes=1 --main_process_port=51999 -m lmms_eval --tasks textvqa_val --model vora --model_args pretrained=shourovj/vora-ours --batch_size 1 --log_samples --output_path ./logs/ --limit 10
```

Evaluate own model
```
export HF_TOKEN={your_hf_token}
cp generation_files/* {your_model_dir}
python3 -m accelerate.commands.launch --num_processes=8 --main_process_port=51999 -m lmms_eval --tasks textvqa_val --model vora --model_args pretrained={your_model_dir} --batch_size 1 --log_samples --output_path ./logs/
```




