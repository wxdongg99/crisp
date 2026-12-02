# Qwen-Image 2.1 条件注入：真实代码实现

所有片段来自 B300 上实际安装的 diffusers 0.41.0：

```
/data/solo/wxd/envs/qwen21_py310/lib/python3.10/site-packages/
```

模型：

```
/data/solo/wxd/models/Qwen-Image-2.1
```

结论：

```
UNet: 每个 block 有 attn1 (self) + attn2 (cross-attn)
Qwen-Image 2.1: 每个 block 只有 attn (self-attention)
text tokens 和 image tokens 在入口拼成 joint sequence
```

---

## 1. 文本编码器输出：pipeline

文件：

```
diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py
```

### 1.1 prompt template + Qwen3-VL

```python
# lines 252-253
if is_t2i:
    prompts = [self.prompt_template_t2i.format(t) for t in prompt]
```

### 1.2 取最后一层 hidden states，并去掉最终 RMSNorm

```python
# lines 303-316
text_model = getattr(self.text_encoder.model, "language_model", self.text_encoder.model)
handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
try:
    outputs = self.text_encoder(**forward_kwargs)
finally:
    handle.remove()
hidden_states = outputs.hidden_states[-1]
```

### 1.3 去掉 system prefix，得到 text embeds 和 image_pad_mask

```python
# lines 318-325
split_hidden_states = list(
    self._extract_masked_hidden(hidden_states, model_inputs.attention_mask)
)
split_hidden_states = [e[self._drop_idx :] for e in split_hidden_states]

image_pad_mask = [
    (sample_ids[sample_mask.bool()] == self._img_token_id)
    for sample_ids, sample_mask in zip(
        model_inputs.input_ids, model_inputs.attention_mask
    )
]
image_pad_mask = [e[self._drop_idx :] for e in image_pad_mask]
```

### 1.4 返回给 transformer

```python
# lines 329-337
prompt_embeds = torch.stack(
    [
        torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))])
        for u in split_hidden_states
    ]
)
encoder_attention_mask = torch.stack(
    [
        torch.cat([u, u.new_zeros(max_seq_len - u.size(0))])
        for u in attn_mask_list
    ]
)
image_pad_mask = torch.stack(
    [
        torch.cat([u, u.new_zeros(max_seq_len - u.size(0))])
        for u in image_pad_mask
    ]
)

return prompt_embeds, encoder_attention_mask, image_pad_mask
```

---

## 2. Denoising loop：文本条件只传一次

文件同样为：

```
pipeline_qwenimage21.py
```

```python
# lines 749-755
# The transformer's img_mask spans the joint sequence,
# so append one slot per 2x2 group of target latents.
def append_target_slots(mask):
    return torch.cat(
        [mask, mask.new_ones(mask.shape[0], latents.shape[1] // 4)],
        dim=1,
    )

image_pad_mask = append_target_slots(image_pad_mask)
```

```python
# lines 783-795
with self.transformer.cache_context("cond"):
    noise_pred = self.transformer(
        hidden_states=latent_model_input,
        timestep=timestep / 1000,
        encoder_hidden_states=prompt_embeds,
        encoder_hidden_states_mask=prompt_embeds_mask,
        img_shapes=img_shapes,
        img_mask=image_pad_mask,
        attention_kwargs=self.attention_kwargs,
        kv_cache=cond_cache,
        kv_cache_mode=kv_mode,
        return_dict=False,
    )[0]
```

注意：

```
self.transformer(...) 只调用一次
encoder_hidden_states=prompt_embeds
不是对每个 block 单独调用一次 cross-attn
```

---

## 3. Transformer 入口：txt_in + joint sequence

文件：

```
diffusers/models/transformers/transformer_qwenimage21.py
```

### 3.1 txt_in 定义

```python
# lines 783-787
self.txt_in = QwenImage21TextProjection(context_in_dim, self.inner_dim, eps=eps)
self.img_in = nn.Linear(in_channels * patch_size * patch_size, self.inner_dim, bias=False)

# one shared modulation for every block
self.modulation = nn.Sequential(
    nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False)
)
```

### 3.2 txt_in 实现

```python
# lines 188-200
class QwenImage21TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)
```

### 3.3 拼 joint sequence

```python
# lines 906-923
hidden_states = self.img_in(hidden_states)
encoder_hidden_states = self.txt_in(encoder_hidden_states)

# Each vision-language image slot stands for 2x2 latent tokens.
repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

target_tokens = math.prod(img_shapes[0][-1])
joint_hidden_states = torch.cat(
    [
        encoder_hidden_states,
        encoder_hidden_states.new_zeros(
            batch_size,
            target_tokens // 4,
            encoder_hidden_states.shape[2],
        ),
    ],
    dim=1,
)

joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
joint_hidden_states[:, image_pad_mask] = hidden_states
```

两个关键点：

```python
encoder_hidden_states = self.txt_in(encoder_hidden_states)
joint_hidden_states = torch.cat([encoder_hidden_states, ...], dim=1)
```

文本条件就是在这里进入 joint sequence 的。

---

## 4. 32 个 block 的循环

```python
# lines 982-1010
for index_block, block in enumerate(self.transformer_blocks):
    layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
    ...
    joint_hidden_states = block(
        hidden_states=joint_hidden_states,
        modulation=modulation,
        rotary_emb=rotary_emb,
        attention_mask=attention_mask,
        target_token_mask=modulation_mask,
        layer_cache=layer_cache,
        kv_cache_mode=kv_cache_mode,
        cache_write_slice=cache_write_slice,
        segments=block_segments,
        key_valid=block_key_valid,
    )
```

注意 block 的输入只有：

```python
hidden_states=joint_hidden_states
```

没有：

```python
encoder_hidden_states=...
```

---

## 5. Block 内部只有 self-attention

```python
# lines 599-602
self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
self.attn = QwenImage21Attention(
    dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps
)
self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
self.img_mlp = QwenImage21SwiGLUFeedForward(
    hidden_size=dim, mlp_hidden_size=dim * mlp_ratio
)
```

没有 `attn2`，没有 `cross_attention`。

forward：

```python
# lines 630-644
img_modulated, img_gate1 = self._modulate(
    self.img_norm1(hidden_states), mod1, target_token_mask
)

attn_output = self.attn(
    hidden_states=img_modulated,
    attention_mask=attention_mask,
    rotary_emb=rotary_emb,
    layer_cache=layer_cache,
    kv_cache_mode=kv_cache_mode,
    cache_write_slice=cache_write_slice,
    segments=segments,
    key_valid=key_valid,
)

hidden_states = hidden_states + img_gate1.tanh() * attn_output

img_modulated2, img_gate2 = self._modulate(
    self.img_norm2(hidden_states), mod2, target_token_mask
)

hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)
```

`self.attn(hidden_states=...)` 的输入已经是 joint sequence，因此文本 token 和图像 token 一起做 self-attention。

---

## 6. Attention 实现：Q/K/V 都来自同一个 hidden_states

```python
# lines 570-580
self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
self.to_out = nn.ModuleList([
    nn.Linear(self.inner_dim, dim, bias=False),
    nn.Dropout(0.0),
])
self.norm_q = RMSNorm(dim_head, eps=eps)
self.norm_k = RMSNorm(dim_head, eps=eps)

def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
    return self.processor(self, hidden_states, **kwargs)
```

attention processor 的签名：

```python
# lines 474-485
def __call__(
    self,
    attn: "QwenImage21Attention",
    hidden_states: torch.Tensor,
    attention_mask: Any | None = None,
    rotary_emb: torch.Tensor | None = None,
    layer_cache: QwenImage21KVLayerCache | None = None,
    kv_cache_mode: str | None = None,
    cache_write_slice: slice | None = None,
    segments: list[tuple[int, int, bool]] | None = None,
    key_valid: torch.Tensor | None = None,
) -> torch.Tensor:
```

没有 `encoder_hidden_states` 参数。

---

## 7. FFN

```python
# lines 203-212
class QwenImage21SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.out(
            self.activation_fn(self.gate_layer(hidden_states))
            * self.proj(hidden_states)
        )
```

---

## 8. 我们的 TI 注入实现

文件：

```
highres/textual_inversion_qwen21.py
```

```python
# lines 109-122
embed = text_encoder.get_input_embeddings()
safe_ids = ids.clone()
if insert:
    safe_ids[ids == placeholder_id] = 0
inputs_embeds = embed(safe_ids)

if insert:
    inputs_embeds = torch.cat(
        [
            inputs_embeds[:, :p],
            vec.to(inputs_embeds.dtype).unsqueeze(0),
            inputs_embeds[:, p + 1:],
        ],
        dim=1,
    )
    attn = torch.cat(
        [
            attn[:, :p],
            attn.new_ones(1, num_vectors),
            attn[:, p + 1:],
        ],
        dim=1,
    )
```

然后经过 Qwen3-VL、去掉最终 norm、drop system prefix：

```python
# lines 124-143
text_model = getattr(text_encoder.model, "language_model", text_encoder.model)
handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
try:
    outputs = text_encoder(
        inputs_embeds=inputs_embeds,
        attention_mask=attn,
        output_hidden_states=True,
    )
finally:
    handle.remove()

hidden = outputs.hidden_states[-1]
valid = hidden[attn.bool()].unsqueeze(0)
hidden = valid[:, pipe._drop_idx:]
enc_mask = None
return hidden, enc_mask
```

`vec` 是唯一可训练的 TI 参数。

---

## 9. 真实 forward probe

在 B300 上加载**真实预训练 transformer**：

```python
model = QwenImage21Transformer2DModel.from_pretrained(
    "/data/solo/wxd/models/Qwen-Image-2.1",
    subfolder="transformer",
    torch_dtype=torch.bfloat16,
)
```

构造：

```text
L  = 5 text tokens
HW = 4 image tokens
joint length = 9
```

输出：

```text
BLOCK0 CHILDREN: ['img_norm1', 'attn', 'img_norm2', 'img_mlp']
ATTN2/CROSS NAMES: []
N attention modules: 32
N transformer blocks: 32

OUTPUT: (1, 9, 64)

ATTN INPUT SHAPES:
[(1, 9, 4096), (1, 9, 4096), (1, 9, 4096)]
...
[(1, 9, 4096), (1, 9, 4096)]

N hooks: 32
unique lengths: [9]
expected joint length: 9
```

---

## 10. 结论

```text
UNet / SDXL:
    text condition -> 每个 block 的 attn2 cross-attention

Qwen-Image 2.1:
    text condition
    -> txt_in once
    -> concat with image tokens
    -> joint sequence
    -> 32 blocks 的 self-attention 都能看到 text tokens
    -> 没有 attn2 / cross-attention
```

所以“条件向量注入到每一层”这句话在 Qwen2.1 里应改成：

```text
条件向量先进入 Qwen3-VL，
然后作为 text tokens 留在 joint sequence 中，
被全部 32 层 self-attention 处理。
```
