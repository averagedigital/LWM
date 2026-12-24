# Fixed workspaces for unconstrained Russian responses

Both experiments use the reviewed messages archive from
[OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1)
(Apache-2.0). Run from the repository root with the main PyTorch dependency.
Training requires CUDA. Use fresh output filenames.

```sh
mkdir -p runs/text
curl -fL https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/2023-04-12_oasst_ready.messages.jsonl.gz -o runs/text/oasst.gz
python -m latent.scratch runs/text/scratch.pt --train runs/text/oasst.gz
python -m latent.scratch runs/text/scratch.pt --ask 'Почему листья меняют цвет?'
```

The standalone character model initializes all weights randomly. A GRU reads the
prompt. Sixteen slots attend to the encoded characters and each other for three
rounds. A separate autoregressive GRU sees only the slots and previous answer
characters. Training clips inputs to 256 and targets to 384 characters. CPU
generation accepts up to 256 input characters and emits at most 200 characters.

Both loaders use root Russian prompts and rank-zero human replies. They exclude
deleted, synthetic, unapproved and selected flagged messages, remove repeated
normalized questions and answers, and split by a stable hash of the question.
Reported losses average per-response negative log likelihood with the correct
answer prefix. A cyclic shift tests sensitivity to the prompt.

## Optional frozen language model experiment

This measures prompt memory compression with an existing language model.
Install the optional dependencies and download the
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
checkpoint (Apache-2.0) into a local directory.

```sh
python -m pip install -r latent/requirements.txt
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir runs/text/qwen
python -m latent.experiment runs/text/qwen runs/text/slots.pt --train runs/text/oasst.gz
python -m latent.experiment runs/text/qwen runs/text/slots.pt --evaluate runs/text/oasst.gz
python -m latent.experiment runs/text/qwen runs/text/slots.pt --ask 'Объясни простыми словами, почему листья осенью меняют цвет.'
```

The frozen model reads the entire prompt and generates the response. A trained
slot module pools its prompt keys and values into 16 positions per layer before
decoding, preserving the constant chat prefix and original position offsets.
Evaluation compares full memory, positional pooling, one and three updates,
and a different prompt. Only inputs of 17–256 tokens and the first 64 target
tokens enter this experiment. Losses per token and per character have different
units. For generation only, --numbers reserves slots for decimal tokens, up to 16.
Neither model guarantees factual correctness or safe handling of private data.
