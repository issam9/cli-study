import torch


def prepare_unprimed_batches(sentences, tokenizer, batch_size, device, max_length):
    batches = []
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i : i + batch_size]
        encodings = tokenizer(
            batch_sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        input_ids = encodings.input_ids
        attention_mask = encodings.attention_mask
        shift_labels = input_ids[..., 1:].contiguous()

        sentence_mask = torch.zeros(shift_labels.shape, device=device, dtype=torch.float32)
        sentence_mask[:, 1:] = 1.0

        shifted_attention_mask = attention_mask[..., 1:].contiguous().float()
        final_mask = sentence_mask * shifted_attention_mask
        valid_token_count = final_mask.sum(dim=1).clamp(min=1.0)
        batches.append((input_ids, attention_mask, shift_labels, final_mask, valid_token_count))
    return batches


def prepare_primed_batches(sentences, translations, tokenizer, batch_size, device, max_length):
    batches = []
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i : i + batch_size]
        batch_translations = translations[i : i + batch_size]

        translation_lens = [len(tokenizer.encode(t, add_special_tokens=False)) for t in batch_translations]
        sentence_lens = [len(tokenizer.encode(s, add_special_tokens=False)) for s in batch_sentences]
        combined_texts = [f"{t} {s}" for t, s in zip(batch_translations, batch_sentences)]

        encodings = tokenizer(
            combined_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        input_ids = encodings.input_ids.to(device)
        attention_mask = encodings.attention_mask.to(device)
        shift_labels = input_ids[..., 1:].contiguous()

        sentence_only_mask = torch.zeros(shift_labels.shape, device=device, dtype=torch.float32)
        seq_len_minus_1 = sentence_only_mask.shape[1]
        for j, (t_len, s_len) in enumerate(zip(translation_lens, sentence_lens)):
            max_pos = min(t_len + s_len, seq_len_minus_1)
            if t_len < max_pos:
                sentence_only_mask[j, t_len:max_pos] = 1.0

        shifted_attention_mask = attention_mask[..., 1:].contiguous().float()
        final_mask = sentence_only_mask * shifted_attention_mask
        valid_token_count = final_mask.sum(dim=1).clamp(min=1.0)
        batches.append((input_ids, attention_mask, shift_labels, final_mask, valid_token_count))
    return batches


def evaluate_batches(model, batches):
    all_ll = []
    with torch.inference_mode():
        for input_ids, attention_mask, shift_labels, final_mask, valid_token_count in batches:
            outputs = model(input_ids, attention_mask=attention_mask)
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            true_token_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            sum_log_probs = (true_token_log_probs * final_mask).sum(dim=1)
            all_ll.append(sum_log_probs / valid_token_count)
    return torch.cat(all_ll, dim=0)


def score_sentences(model, tokenizer, sentences, batch_size=32, translations=None):
    max_length = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 256))
    if translations is not None:
        batches = prepare_primed_batches(sentences, translations, tokenizer, batch_size, model.device, max_length)
    else:
        batches = prepare_unprimed_batches(sentences, tokenizer, batch_size, model.device, max_length)
    return evaluate_batches(model, batches).cpu()


def evaluate_accuracy(model, good_batches, bad_batches) -> float:
    good_probs = evaluate_batches(model, good_batches)
    bad_probs = evaluate_batches(model, bad_batches)
    return (good_probs > bad_probs).float().mean().item()
