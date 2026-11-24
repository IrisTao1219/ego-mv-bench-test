"""Convert consolidated training weights to a merged HF model for existing inference."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='Consolidated pytorch_model.bin, not a ZeRO shard')
    p.add_argument('--training-config', type=Path, required=True, help='The training run config.yaml')
    p.add_argument('--base-model', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists():
        p.error('Output directory already exists; choose a new directory')

    import torch
    from omegaconf import OmegaConf
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = OmegaConf.load(a.training_config)
    peft_cfg = OmegaConf.to_container(cfg.model.net.peft_config, resolve=True)
    processor = AutoProcessor.from_pretrained(a.base_model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        a.base_model, dtype=torch.float32, device_map='cpu', local_files_only=True)
    if model.get_input_embeddings().num_embeddings != len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))
    model.model.language_model = get_peft_model(model.model.language_model, LoraConfig(**peft_cfg))

    weights = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    for container in ('state_dict', 'module', 'model'):
        if container in weights and isinstance(weights[container], dict):
            weights = weights[container]
            break
    state = {}
    action_keys = []
    for key, value in weights.items():
        key = key.removeprefix('module.')
        if not key.startswith('qwen_model.'):
            raise ValueError(f'Unexpected training checkpoint key: {key}')
        key = key.removeprefix('qwen_model.')
        if key.startswith('action_head.'):
            action_keys.append(key)
            continue
        state[key] = value
    if not any('lora_A.' in key for key in state):
        raise ValueError('No LoRA weights found; check the checkpoint format')
    # Fail on missing/extra weights rather than silently evaluating the base model.
    model.load_state_dict(state, strict=True)
    del weights, state
    model.model.language_model = model.model.language_model.merge_and_unload(safe_merge=True)
    model.to(dtype=torch.bfloat16)
    model.config.use_cache = True
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = True
    a.output_dir.mkdir(parents=True)
    model.save_pretrained(a.output_dir, safe_serialization=True)
    processor.save_pretrained(a.output_dir)
    provenance = dict(checkpoint=str(a.checkpoint.resolve()),
                      training_config=str(a.training_config.resolve()),
                      base_model=a.base_model, lora_merged=True,
                      excluded_action_head_keys=action_keys,
                      evaluation_protocol='Existing turn-based language generation; action head unused')
    (a.output_dir / 'finetune_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Merged model saved to {a.output_dir}; action head excluded: {action_keys}')


if __name__ == '__main__':
    main()
