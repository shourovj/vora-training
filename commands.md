command to run the evaluation ------------
```
python3 -m accelerate.commands.launch --num_processes=1 --main_process_port=51999 -m lmms_eval --tasks textvqa_val --model vora --model_args pretrained=shourovj/vora-ours --batch_size 1 --log_samples --output_path ./logs/ --limit 10
```

```
python3 -m accelerate.commands.launch --num_processes=1 --main_process_port=51999 -m lmms_eval --tasks textvqa_val --model vora --model_args pretrained=Hon-Wong/VoRA-7B-Base --batch_size 1 --log_samples --output_path ./logs/ --limit 5
```


```
python3 tools/parquet2json.py --dataset_dir=./raw_pretraining_data/VoRA-Recap-GLDv2-1.4M --save_dir=pretraining_data/VoRA-Recap-GLDv2-1.4M

```

command to run training:::
```
deepspeed --master_port=20000 train/train.py configs/pretrain_I30M_T6M.yaml
```