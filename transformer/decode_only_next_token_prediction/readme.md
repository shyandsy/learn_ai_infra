# Decode-only Next Token Predixction

It is the first target to build a decode only transfomer model to predict the next token

we use the Shakespeare in the input.txt as the source data

## How to use it

```shell
uv run main.py 2>&1 | tee output.log
```

Training Output (NV GTX 4090)

```shell
step 7750/7840 ( 98.9%) | loss: 0.1493 | 10-step: 1.02s | elapsed: 790.0s | eta: 9.1s
step 7760/7840 ( 99.0%) | loss: 0.1485 | 10-step: 1.02s | elapsed: 791.0s | eta: 8.1s
step 7770/7840 ( 99.1%) | loss: 0.1434 | 10-step: 1.02s | elapsed: 792.0s | eta: 7.0s
step 7780/7840 ( 99.2%) | loss: 0.1426 | 10-step: 1.02s | elapsed: 793.0s | eta: 6.0s
step 7790/7840 ( 99.4%) | loss: 0.1410 | 10-step: 1.02s | elapsed: 794.0s | eta: 5.0s
step 7800/7840 ( 99.5%) | loss: 0.1468 | 10-step: 1.02s | elapsed: 795.1s | eta: 4.0s
step 7810/7840 ( 99.6%) | loss: 0.1493 | 10-step: 1.02s | elapsed: 796.1s | eta: 3.0s
step 7820/7840 ( 99.8%) | loss: 0.1405 | 10-step: 1.02s | elapsed: 797.1s | eta: 1.9s
step 7830/7840 ( 99.9%) | loss: 0.1491 | 10-step: 1.02s | elapsed: 798.1s | eta: 0.9s
Saved ckpt.pt
Total training time 799.12s
Detailed Breakdown: 
        data_loading:           2.07(0.26%)
        forward:                289.56(36.23%)
        loss_computation:       1.77(0.22%)
        backward:               492.80(61.67%)
        weight_updates:         11.15(1.40%)
        others:                 1.77 (0.22%)
```

Inference Output

```shell
$ uv run infer.py 
Loaded on cuda | config={'batch_size': 128, 'block_size': 256, 'vocab_size': 65, 'd_model': 256, 'n_head': 8, 'n_layer': 8}
--- Generated ---
The king's blood to the neck, and made good weep with another.
Pray now, what news? Watch marry and petition
Made pardonards: they are general's unto
The figurestriest her of blindness and stage,
Have I not heard of their death banish'd,
But this murdere

$ uv run infer.py 
Loaded on cuda | config={'batch_size': 128, 'block_size': 256, 'vocab_size': 65, 'd_model': 256, 'n_head': 8, 'n_layer': 8}
--- Generated ---
The univermant of hearts,
Save upon the deep of Tybalt Ogagest my freedom,
That shall Romeo by my lady so dead;
But Romeo was the drop of hence is made.
Meantime, let's me joy Hotbs and made good me.
And what blind Henry Parter, Cheria
Thou didly hilk an
```
