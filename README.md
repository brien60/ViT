# ViT
A from-scratch implementation of a Vision Transformer (ViT) in PyTorch, based on the original ViT paper:
"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale".

## Lessons:

Experiment with different lr schedulers, try CosineAnnealingLR before warm restarts

Make sure data augmentations are in the correct order

Did not actually create separate EncoderBlocks, instead just copied a single one `num_encoder` times.

Remember dropout should always be switched off for eval (flash attention dropout)

Have separate LNs for mlp and attn, also layer norm the cls token before classification

Accumulate loss*batch size and then divide by number of samples at the end to avoid overweighing the last batch when `samples % batch_size != 0`

Since the CPU was the bottleneck, the model size had room for growth without sacrificing training time

Initialize `E_pos`/`CLS` with std 0.02 (was `randn`, std 1.0) so that they don't dominate the early gradient

Use AdamW param groups to decay only 2D weights — biases, LayerNorms, and `E_pos`/`CLS` get `weight_decay=0` (previously everything was decayed)

Using a 2-layer-MLP for classification head was indistinguishable from a linear head.

## Summary of Optimizations:
- use detach() instead of item() (moves data to cpu, forces cuda sync)
- non_blocking, persistent_workers. (add more)

- Increasing prefetch_factor did not meaningfully improve throughput.

- Full training throughput pre-optimizations: 2,800 img/s. SM util (GPU util) was jumping between 0-5% and 90-96%

- GPU-only training throughput using dummy data was 17,255 img/s, meanwhile the DataLoader throughput was 3,485 img/s

- 20 workers was found to be the best configuration out of 4, 8, 12, 16, 20, and 24 workers. 20 workers initially resulting in an OOM when beginning the evaluation step, so the num_workers for the eval dataloaders was lowered, and persistent workers turned off for it.

- Using conditional RGB converting improved throughput by ~13%

- Moving uint8 -> float32 conversion and image normalization from the CPU to the GPU end increased DataLoader throughput by ~68.6% (3,653 -> 6,167 img/s).

### Closing Thoughts
- The main bottleneck is CPU-side image preprocessing rather than GPU computation

- GPU-side augmentation was considered but not implemented due to the complexity of handling variable-sized source images (likely needing padding) and the uncertain end-to-end benefit.

- Further optimization put off in favor of starting ImageNet training and experiment tracking.


## Experiments

### Architecture

- 6 blocks, 256 embd_size, 4 heads: Baseline architecture (6,531,792 parameters)

- 10 blocks, 192 embd_size, 3 heads (5,744,912 parameters): Increasing depth while reducing head count at a similar parameter budget. Embedding dim per head remained the same. 

- Performance was nearly indistinguishable from the baseline (less than 1 pp difference)

### Optimization
- Using warmup of 5 epochs was found to be slightly better than without warmup. Thus, the following experiments all use the same warmup.

- Cosine decay on baseline, 1e-3 -> 1e-5 (50 epochs): Reached approximately 50% validation accuracy by epoch 45.

- Cosine decay on baseline, 1e-3 -> 1e-5 (100 epochs): Performed worse than 1e-3/50.

- Cosine decay, 5e-4 -> 1e-5 (100 epochs): Achieved 55% validation accuracy and 62% training accuracy.
    - Extended training, 1e-5 → 1e-6: Validation accuracy largely plateaued around 55.5%.
    - About the same results on the deeper model

- Cosine decay on deeper model, 1e-3 -> 1e-5 (50 epochs), followed by 1e-5 → 1e-6 for remaining 50 epochs. Reached 53.56% validation accuracy at epoch 60, with diminishing improvements after.

- Cosine decay on deeper model, 5e-4 -> 1e-5 (100 epochs), dropout reduced to 0.1. Reached 58.4% validation accuracy.
    - Changed effective batch size from 256 to 4096, and increased lr to 1e-3. Reached 60.8% validation accuracy.
    - Retained batch size, halved lr to 5e-4. Cut experiment at epoch 90 (55 validation accuracy) because learning plateaued.
    - Retained batch size, doubled lr to 2e-3. Achieved best validation accuracy of 63.2% at epoch 95.
    - Retained batch size, increased lr to 3e-3. Achieved best validation accuracy of 64.2% at epoch 100.
    - Increased lr to 5e-3, model performance fell behind.

- Refactor occurred, new baseline (same config as 64.2% run):
  - achieved 64.6% validation accuracy at epoch 100
  - extended training to 150 epochs, achieved 67.5% validation accuracy at epoch 150

- Fine-tuned 67.5% val acc checkpoint on cifar10: achieved 96.3% test accuracy

- Looping encoders 4-7 two times (k=2) achieved 67.56% validation accuracy, a negligible increase to k=1
- k=3 achieved 69.24% validation accuracy, a ~1.7pp increase

