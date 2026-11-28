# fp16 training and graph-replayed decoding make the 2080 Ti pilot about 3.5 times faster

**Conclusion.** On the RTX 2080 Ti the pilot spent most of its time in bf16 arithmetic the card
does not have: Turing has fp16 tensor cores but no bf16 ones, and no fused attention kernel takes
bf16. Training under fp16 autocast, with the weights and the 8-bit optimizer still in bf16 and a
dynamic loss scale, runs an 8k `sft` step in 15.0 s instead of 49.8 s at the same loss (step 0:
1.3315 against 1.3319 on the same rows). Eval decoding was capped twice over, by emulated bf16
matmuls on the GPU and by about 36 ms of Python per step on the CPU, so fp16 alone gained 9%;
replaying each greedy decode step as a CUDA graph over a preallocated cache, in fp16, answers
15 MATH500 problems in 68 s instead of 237 s. Together they take the remaining pilot from roughly
11 to 13 GPU-days to roughly 3.

A full 1,000-step `sft` run in fp16 (`pilot-0p6b-8k-fp16/sft-s0`) against the bf16 pilot's
`sft-s0`, same rows in the same order: the logged loss differs by -0.0005 nats per token on
average (SD 0.0006, largest 0.0059 over 1,000 steps; think and answer alike), the final step's
loss is 1.0214 against 1.0228, throughput 2,759 against 838 tokens per second, no step was
skipped and the loss scale grew from 2^14 to 2^19. On 247 held-out rows (`tools.heldout_loss`, CPU fp32), the fp16 run's
loss is 0.0006 nats per token above the bf16 run's (SE 0.0001; answer tokens 0.0001, SE 0.0002),
against the 0.155 both gained over the base model. The candidate's full verdict eval runs at
about 158 answers per hour against about 37 on the bf16 path.

Measurements (RTX 2080 Ti, torch 2.14, [summary.json](summary.json)):

| What | bf16 | fp16 |
| --- | ---: | ---: |
| Matmul 8192x1024x3072, TFLOPS | 4.2 | 27.5 |
| Fused attention, 16 heads x 4,096 tokens | no kernel (fp32 copy: 16.7 ms) | 3.5 ms |
| `sft` training step, 8 rows of up to 8k tokens | 49.8 s, 4.9 GiB | 15.0 s, 5.4 GiB |
| `full` / `moe` training step | 52.5 s (`full-s0`, 45 steps) / about 62 s (scaled from one-row steps) | 13.1 s / 15.4 s, 8.1 / 8.4 GiB |
| 15 MATH500 problems, 2,048-token cap, batch 5, current decode | 237 s | 196 to 217 s |
| The same with `--decode graph` | | 68 s (`full` 86 s, `moe` 96 s) |

Why fp16 is safe for Qwen3 here: on three 8k training rows the largest absolute value at any
linear layer's input or output, or in the residual stream, is about 8,100 (the massive
activation layer 2 writes), an eighth of fp16's 65,504. The loss scale stayed at its starting
2^14 with no skipped steps.

Agreement of the answers, characters before two decodes of the same 15 problems first differ
(median): graph decode against the current decode, both fp16, 2,328 (3 of 15 identical);
current decode fp16 against bf16, 300. On CPU, graph decode reproduces `generate` token for
token for the plain, `full`, `lora` and `moe` arms with refills and mode switches
(`tests/test_eval_refill.py`); on the GPU a captured graph reproduces the uncaptured step for
each arm (`tests/test_gpu.py`). Greedy decodes at different precisions always drift apart;
bf16, with 8 mantissa bits to fp16's 11, is the noisier of the two.

**Conditions.** `cloud/moe-fix` plus `overnight/fp16`. Training: `chained_transformer.train
--compute-dtype float16`, data `ot3-natural-8k`, seed 0, the pilot's settings. Evals:
`evals.run --dtype float16 --decode graph --attention lean --batch-size 5`, `sft-s0`'s bf16
checkpoint and base-converted `full` and `moe` checkpoints (identical modes). The matmul and
attention timings ran beside a live eval, so their absolute values are low; the ratios are what
matter. The decode profile (bf16, batch 5, 2k context): 39.5 ms per step, 62% in emulated bf16
matmuls, 20% copying the cache to fp32.

**Limitations.** One seed of training; accuracy compared on 15 problems only, too few to see a
difference of a few points. fp16 and bf16 runs are not interchangeable: every arm of one pilot
must use the same setting.

**Disposition.** Retained. Raw logs and the converted checkpoints in
`~/ct-overnight/artifacts/{fp16-check,graph-check}` are disposable once this page is final.
