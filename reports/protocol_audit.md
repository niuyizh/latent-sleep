# Official Inference Protocol Audit

固定源码：Latent-SFT `13ef4e46...`；Latent-GRPO `e70deb8e...`。

## 1. Latent Token 如何生成？

模型在当前 prefix 上前向，取最后位置 logits。若 argmax 不是 `</think>` 的首 token（LLaMA 为 524），将 logits 映射为一个连续词嵌入混合向量；该向量不是离散 token，也不是最后层 hidden state。

## 2. Top-K token embedding 如何加权？

无噪声时，先取 logits 的 Top-K（发布模型 K=10），在这 10 个值内 softmax，再对输入 embedding matrix 的相应 10 行做加权和。官方 SFT 代码见 `third_party/Latent-SFT/src/modeling/modeling_stage2.py:420` 与 `:438`。

## 3. Gumbel Noise 在哪里加入？

- SFT 的 HF evaluator：先固定原始 Top-10，对 Top-10 log-prob 加标准 Gumbel，再除以 temperature 做 softmax；噪声只改变权重，不改变支持 token（`:421–434`）。
- GRPO 的定制 SGLang evaluator：在 nucleus（至少包含原始 Top-10）内对完整 log-prob 加截断到 `[-1.5,3]` 的 Gumbel，再按扰动后分数重新选 Top-10（`sampler.py:73–122`）。one-sided 变换是显式开关；发布低难度 evaluator 默认不启用。
- 因此本项目的噪声路径按模型分别复现，不能用一个统一实现替代。

## 4. 连续向量如何输入下一轮 Transformer？

Top-K 加权和扩展为 `[batch,1,hidden]`，下一轮通过 `inputs_embeds` 直接输入（SFT `:405–406, :438–444`）。本项目分别保存产生该向量的 hidden、logits 统计和实际进入下一轮的 embedding。

## 5. 如何从连续推理切换到文本生成？

每个 latent step 都用 logits argmax 检查 `</think>` 首 token。触发后不把候选 Top-K 混合当作 latent input，而是输入完整的 `</think>` token 序列，再按 temperature=0.6、top-p=0.95 采样显式答案。两个 checkpoint 的 `<think>` 为 `[14023,771,29]`，`</think>` 为 `[524,27963,29]`。

## 6. KV Cache 如何更新？

官方 HF 循环把每步 `outputs.past_key_values` 传入下一步（SFT `:405–417`）。发布代码在 latent 阶段完成后又用完整 embedding 序列重新前向进入 `generate`（`:462–476`）；本项目为了严格干预，保留逐步 cache，并在 E2 对共享 prefix 保存 BF16 KV cache，同时从同一 cache 输入不同插值向量实际续推。

## Interpretation Boundary

论文中的 “latent mixture non-closure” 是训练期同一 prefix 下多条正确路径共同更新可能产生无效均值的论证。本项目 E2 只检验推理期的相邻问题：两个正确连续输入的插值是否仍有有效后续。即使观察到性能下降，也不能直接证明训练期机制相同。

