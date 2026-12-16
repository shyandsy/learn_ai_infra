# Decode-only Next Token Predixction

It is the first target to build a decode only transfomer model to predict the next token

we use the Shakespeare in the input.txt as the source data

## How to use it

```shell
uv run main.py 2>&1 | tee output.log
```

Training Output (NV GTX 4090)

```shell
Total training time 996.92s
Detailed Breakdown: 
	data_loading:		4.31(0.43%)
	forward:		352.44(35.35%)
	loss_computation:	4.09(0.41%)
	backward:		614.11(61.60%)
	weight_updates:		19.17(1.92%)
	others:			2.80 (0.28%)
```

Inference Output

```shell
$ uv run infer.py
Loaded on mps | config={'batch_size': 128, 'block_size': 256, 'vocab_size': 65, 'd_model': 256, 'n_head': 8, 'n_layer': 8}
--- Generated ---
The deader constant babe.
I give my dear and my state two
In suspeche and feeding for yourself,
I but them them of one the abuses for Rome
Man that have corse; they call him promise
What's the prettiest bend of the butcher lives
Of From money, false from
```
