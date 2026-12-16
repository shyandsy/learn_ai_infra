# Learn AI Infra

Learn AI Infra step by step

1. understanding the model (math & memory)
2. implement it from scratch
3. profile & optimize performance
4. explain it out

## How to start

```shell
# install uv environment
make install 

# install dependencies
make init
```

## Topics

### Transformer

#### Decode-only Next Token Prediction

##### source code

transformer/decode_only_next_token_prediction

Read: transformer/decode_only_next_token_prediction/readme.md

##### Trainging

```shell
uv run main.py
```

output:
transformer/decode_only_next_token_prediction/output.txt

#### inference

```shell
uv run infer.py
```
