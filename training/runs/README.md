# Training records from Colab

**Start with the bridge inspection.** The first notebook explains how I trained and tested a translation adapter. The second lets you inspect the code and logs from a separate Gemma experiment. Both can be read without a GPU.

| Notebook | What you can check | Runnable companion |
| --- | --- | --- |
| [NLLB R4 on a Tesla T4](nllb-r4-t4.ipynb) | **Teaching walkthrough.** Compare two messages, reconstruct one loss and see why rewriting the source time helped. Three short Python cells run offline. | [06 · NLLB](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/notebooks/06_nllb_r4_lora_training.ipynb) |
| [Gemma 3 1B-IT on an L4](gemma-300k-l4.ipynb) | **Annotated Colab record.** Trace the Kaggle download in cell 7, the adapter in cell 11 and the L4 optimizer loop in cell 20 through update 9,376. | [05 · Gemma](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/notebooks/05_gemma_300k_lora_gpu.ipynb) |

The runnable companions start with an offline review of saved results after the repository is available. They offer separate GPU paths. The public NLLB demonstration uses two updates on public examples. Historical reruns require the exact original inputs and access to the base models.

## Which weights carried forward?

Every NLLB experiment used the same frozen [NLLB-200-distilled-600M revision](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/training/model_snapshot.py). Only R2 inherited a trained adapter.

| Experiment | Adapter at the first update | Optimizer updates | What the comparison addresses |
| --- | --- | ---: | --- |
| R1 | Fresh rank 8 | 9,375 | One pass over 300,000 official pairs |
| R2 official and mixed | Two copies of the trained R1 adapter, each with a fresh optimizer | 192 each | Replace 384 of 6,144 presentations with everyday messages while matching the budget |
| R3 | Fresh rank 16 | 450 | Joint change in initialization, trainable layers, data, objective and schedule. The saved R2 mixed adapter was an evaluation reference. |
| R4 digits and words | Two new rank-16 adapters with the same initial tensors as R3 | 450 each | Change the English format of 108 clock targets and their paired alternatives. Keep every source and minibatch fixed. |

The R3 and R4 runs each used 2,316 distinct training rows and 14,400 presentations. The final R4 digits weights have **450 updates** in their training history. The total across experiments measures optimizer activity across separate models.

## The handoff in the original code

### R1 · Train on official documents

Original Colab cell 12, lines 10–11. The [complete trainer](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/training/train_nllb.py#L107-L154) matches the archived script byte for byte. Its completion record lists 300,000 examples and 9,375 updates. The training cell in the saved export lacks an execution count.

```python
    proc = call("train_nllb.py", "--data-dir", PILOT, "--model-dir", MODEL, "--run-dir", RUN,
                "--time-limit-minutes", TRAIN_MINUTES, check=False)
```

### R2 · Continue the saved R1 adapter

Original `train_round2.py`, lines 111–114, then selected Colab output. The tensor fingerprint recomputed from the final R1 file matched both loaded adapters before the first update.

```python
 print(f'{name}: loading fresh frozen base and TRAINABLE existing round1 LoRA',flush=True)
 base=AutoModelForSeq2SeqLM.from_pretrained(model_dir,local_files_only=True,use_safetensors=False,dtype=torch.float16,attn_implementation='sdpa')
 model=PeftModel.from_pretrained(base,root/'final_adapter',is_trainable=True,local_files_only=True,autocast_adapter_dtype=True).cuda()
 checks=inspect_trainable(model,parent)
```

```text
official_replay: loading fresh frozen base and TRAINABLE existing round1 LoRA
mixed: loading fresh frozen base and TRAINABLE existing round1 LoRA
ROUND2_COMPLETE: 384 raw predictions; both 192-update checkpoints verified.
```

### R3 · Start a separate rank-16 experiment

Original `train_r3.py`, lines 203–206 and 327–332. The R2 comparator enters the workflow after training. The rank, layer selection and loss changed together, so this comparison cannot isolate any one of those changes.

```python
 runtime_seed();torch.cuda.reset_peak_memory_stats()
 base=AutoModelForSeq2SeqLM.from_pretrained(model_dir,local_files_only=True,use_safetensors=False,dtype=amp_dtype,attn_implementation='sdpa')
 cfg=LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,r=16,lora_alpha=32,lora_dropout=0.05,target_modules=TARGETS,bias='none',init_lora_weights=True,base_model_name_or_path=MODEL_ID,revision=REVISION)
 model=get_peft_model(base,cfg).cuda()
```

```python
 receipt=train(rows,plans,epochs,root,out,model_dir,tok,runtime)
 results=[]
 results+=predictions('base',None,cases,out,model_dir,tok,[4,1])
 results+=predictions('r3',out/'final_adapter',cases,out,model_dir,tok,[4,1])
 comparison=root/'r2mixed_adapter'
 if comparison.is_dir():results+=predictions('r2mixed',comparison,cases,out,model_dir,tok,[4])
```

```text
Fresh LoRA verified: 8650752 trainable fp32 parameters; base trainable=0; all initial B tensors zero.
R3_COMPLETE: 450 updates, 800 raw translations, final adapter verified.
```

### R4 · Hold the initialization fixed

The original R4 helper `r3_recipe.py` is byte-identical to the original R3 trainer. The [R4 walkthrough](nllb-r4-t4.ipynb) uses short teaching examples. The [launcher](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/training/train_r4.py#L327-L376) calls the trainer twice and later loads the trained R3 adapter for evaluation. Both R4 arms started with the same tensor fingerprint as R3. All three ended with distinct fingerprints.

### Selected original R4 output

These lines come from the T4 console in original cell 2. The launcher printed `R3` inside each run because R4 reused the training function. The 760 translations include training diagnostics and controls. Only 48 messages count towards the main clock test.

```text
R4_ARM_START digits: 450 updates; fresh original R3 initialization.
R3: durable checkpoint 450/450
R4_ARM_COMPLETE digits
R4_ARM_START words: 450 updates; fresh original R3 initialization.
R3: durable checkpoint 450/450
R4_ARM_COMPLETE words
R4_COMPLETE: 900 optimizer updates; 760 raw greedy translations across four models.
COMPLETE | ZIP: /content/NLLB_R4_formats_results.zip | MiB: 93.39 | SHA256: a611d888d5d45ebe9a8c220a5c086d5a59a36ac94901ca281069fc5dd7f2c7e2
```

## How to audit these records

1. Compare the R4 console’s final ZIP digest with `source_archive_sha256` in the [900-step archive](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/results/r4_training_archive.json). All 113 periodic loss lines from each original arm matched the corresponding full-precision records after rounding to four decimals. The excerpt above keeps the completion markers and archive hash.
2. Compare the R4 digits file hash in [lineage.json](lineage.json) with both `r4_spoken` and `r4_normalized` in the [Norm64 record](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/results/norm64_run.json). Both used the same trained adapter. The normalization rule was developed on that panel.
3. Compare the Gemma training cell’s milestone losses with the [run record](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/results/gemma_run.json). The separately evaluated Gemma baseline in Norm64 used the original instruction-tuned model.

File hashes cover the complete files. Tensor fingerprints use sorted tensor names, shapes and raw tensor bytes. They are different identifiers. The manifest was assembled from saved records. It helps check consistency and trace changes. It does not independently certify the cloud session, identify the operator, or replace access to private inputs. The project used coding agents for implementation, checks and notebook preparation. [Project workflow](https://github.com/Silveroboros-dev/slavic-english-slm/blob/b5738611548681ea3d2ba03911a2819ecadccd4f/README.md#compute-tokens-and-workflow)
