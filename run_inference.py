"""Per-recipe-step, completion-first, regular-interval inference."""
import argparse
import copy
import json
import math
import os
import re
import threading
import faulthandler
import logging
from contextlib import contextmanager

from prompts import SILENT_MISTAKE_RESPONSE, DEDUP_RULE, COMPLETION_PROMPT, DETAILED_MISTAKE_PROMPT, SIMPLE_MISTAKE_PROMPT
from pathlib import Path
import time

LOGGER = logging.getLogger('inference.diagnostics')


def setup_diagnostics(output_dir):
    """Keep flushed progress on stderr and in a separate append-only log."""
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    for handler in list(LOGGER.handlers):
        handler.close()
        LOGGER.removeHandler(handler)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    for handler in (logging.StreamHandler(), logging.FileHandler(
            output_dir / 'diagnostics.log', mode='a', encoding='utf-8')):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


@contextmanager
def diagnostic_stage(name, **details):
    """Report blocked stages without changing their timeout or generation policy."""
    began = time.monotonic()
    stopped = threading.Event()
    LOGGER.info('START %s %s', name, details)

    def heartbeat():
        while not stopped.wait(60):
            LOGGER.warning('WAIT %s elapsed=%.1fs %s; Python stacks follow',
                           name, time.monotonic() - began, details)
            for handler in LOGGER.handlers:
                try:
                    faulthandler.dump_traceback(file=handler.stream, all_threads=True)
                except (OSError, ValueError, AttributeError):
                    LOGGER.exception('Could not dump Python stacks')

    worker = threading.Thread(target=heartbeat, name='inference-diagnostics', daemon=True)
    worker.start()
    try:
        yield
    except BaseException:
        LOGGER.exception('FAIL %s elapsed=%.1fs %s', name, time.monotonic() - began, details)
        raise
    else:
        LOGGER.info('END %s elapsed=%.1fs', name, time.monotonic() - began)
    finally:
        stopped.set()
        worker.join()


def input_diagnostics(inputs, torch):
    shapes = {key: list(value.shape) for key, value in inputs.items()
              if hasattr(value, 'shape')}
    memory = {}
    if getattr(torch, 'cuda', None) is not None and torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            memory[index] = dict(allocated_mib=round(torch.cuda.memory_allocated(index) / 2**20),
                                 reserved_mib=round(torch.cuda.memory_reserved(index) / 2**20))
    LOGGER.info('INPUT shapes=%s cuda_memory=%s', shapes, memory)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temporary, path)


def continuation_state(output_dir, samples):
    """Restart the last started video and retain predictions before it."""
    predictions_path = output_dir / 'predictions.json'
    previous = json.loads(predictions_path.read_text()) if predictions_path.is_file() else []
    previous_by_id = {result['video_id']: result for result in previous}
    started = [i for i, sample in enumerate(samples)
               if sample['video_id'] in previous_by_id
               or (output_dir / f"{sample['video_id']}.jsonl").is_file()
               or (output_dir / f"{sample['video_id']}.model_inputs.jsonl").is_file()
               or (output_dir / f"{sample['video_id']}.prediction.json").is_file()]
    if not started:
        return samples, previous
    restart = max(started)
    rerun_ids = {sample['video_id'] for sample in samples[restart:]}
    return samples[restart:], [result for result in previous if result['video_id'] not in rerun_ids]


def load_samples(root, video_ids, limit, start_video_id=None):
    samples = json.loads((root / 'annotations/annotations.json').read_text())
    if not isinstance(samples, list) or not samples:
        raise ValueError('Annotations must be a nonempty list')
    ids = [s['video_id'] for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate video IDs')
    if start_video_id is not None:
        if video_ids:
            raise ValueError('--start-video-id cannot be combined with --video-ids')
        if start_video_id not in ids:
            raise ValueError(f'Unknown start video ID: {start_video_id}')
        samples = samples[ids.index(start_video_id):]
    if video_ids:
        unknown = set(video_ids) - set(ids)
        if unknown:
            raise ValueError(f'Unknown video IDs: {sorted(unknown)}')
        samples = [s for s in samples if s['video_id'] in video_ids]
    samples = samples[:limit] if limit else samples
    for s in samples:
        if not isinstance(s['video_id'], str) or Path(s['video_id']).name != s['video_id']:
            raise ValueError('Invalid video ID')
        if not (root / 'videos' / (s['video_id'] + '.MP4')).is_file():
            raise FileNotFoundError(f"Missing video: {s['video_id']}")
    return samples


def recipe_steps(sample):
    texts, kinds, times = (sample[k] for k in ('texts', 'text_types', 'text_timestamps'))
    if not len(texts) == len(kinds) == len(times):
        raise ValueError('Annotation arrays have different lengths')
    if any(not math.isfinite(t) or t < 0 for t in times) or times != sorted(times):
        raise ValueError('Annotation timestamps must be finite and sorted')
    # Only instructions enter the inference protocol; labels are never prompts.
    return [{'instruction': text, 'start': t} for text, kind, t in zip(texts, kinds, times)
            if kind == 'Instruction']


def check_response(raw, field):
    """Parse case-insensitive YES/NO; never infer NO from malformed output."""
    if field not in ('completed', 'mistake'):
        raise ValueError(f'Unknown decision field: {field}')
    match = re.match(r'^(YES|NO)\b[.\s:!,-]*(.*)$', raw.strip(), re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError('Response must begin with YES or NO')
    positive = match.group(1).upper() == 'YES'
    explanation = match.group(2).strip()
    if positive and not explanation:
        raise ValueError('YES requires a completion explanation or corrective feedback')
    if field == 'completed':
        return {field: positive, 'reason': explanation}
    return {field: positive, 'feedback': explanation if positive else ''}



def prompt_for(stage, instruction, now, recent, mistake_prompt='detailed', explicit_dedup=True,
               silent_negative=False):
    """Fill paper placeholders and append the local mistake deduplication rule."""
    if stage == 'completion':
        template = COMPLETION_PROMPT
    elif stage == 'mistake':
        if mistake_prompt not in ('detailed', 'simple'):
            raise ValueError(f'Unknown mistake prompt: {mistake_prompt}')
        template = (DETAILED_MISTAKE_PROMPT if mistake_prompt == 'detailed'
                    else SIMPLE_MISTAKE_PROMPT)
    else:
        raise ValueError(f'Unknown stage: {stage}')
    # Only model-generated feedback text belongs in this array, never reference labels.
    feedbacks = [entry['feedback'] for entry in recent]
    prompt = template.replace('[prev_detected_mistakes]', json.dumps(feedbacks, ensure_ascii=False)).replace(
        '[recipe_step]', instruction)
    if stage == 'mistake':
        if silent_negative:
            prompt = prompt[:prompt.index('If you observe a mistake answer')] + SILENT_MISTAKE_RESPONSE
        if explicit_dedup:
            rule = (DEDUP_RULE.replace('answer NO', 'remain silent and generate no textual response')
                    if silent_negative else DEDUP_RULE)
            prompt += '\n\n' + rule
    return prompt



def feedback_context(history, now):
    """Keep feedback emitted in the last 60 video seconds, once per exact text.

    Retain the latest occurrence so a repeated reminder refreshes its lifetime.
    """
    seen = set()
    kept = []
    for entry in reversed(history):
        if 0 <= now - entry['time'] <= 60 and entry['feedback'] not in seen:
            seen.add(entry['feedback'])
            kept.append(entry)
    return list(reversed(kept))


def inference_messages(content, prompt, instruction=None, recent=(), assistant_feedback=True):
    """Optionally provide feedback as assistant history before the visual query."""
    messages = []
    if assistant_feedback and recent:
        messages.append({'role': 'user', 'content': 'Current instruction: ' + instruction})
        messages.append({'role': 'assistant', 'content': '\n'.join(
            'Feedback: ' + entry['feedback']
            for entry in recent)})
    return messages + [{'role': 'user', 'content': content + [{'type': 'text', 'text': prompt}]}]


def add_feedback_arguments(parser):
    """Shared independent controls for both inference protocols."""
    parser.add_argument('--assistant-feedback', type=parse_bool, default=True,
                        metavar='{true,false}', help='Include assistant feedback history in both '
                        'stages (default: true); false uses one user message')
    parser.add_argument('--feedback-dedup-rule', choices=('paper', 'explicit'), default='explicit',
                        help='paper: original mistake template; explicit: append the local '
                        'dedup decision rule, independently of assistant feedback')


def parse_bool(value):
    """Parse explicit CLI booleans without treating the string 'false' as true."""
    if value.lower() not in ('true', 'false'):
        raise argparse.ArgumentTypeError('Expected true or false')
    return value.lower() == 'true'


def feedback_prompt_config(args):
    """Record selected policy even when no feedback history has yet been emitted."""
    explicit = args.feedback_dedup_rule == 'explicit'
    return dict(
        assistant_feedback=args.assistant_feedback,
        feedback_dedup_rule=args.feedback_dedup_rule,
        message_structure=('user_assistant_user_with_feedback_history'
                           if args.assistant_feedback else 'single_user'),
        feedback_input_policy=('assistant_history_both_stages_and_detailed_mistake_prompt_array'
                               if args.assistant_feedback else 'detailed_mistake_prompt_array_only'),
        prompt_version='arxiv_2606.09547v2_appendix_D_' + (
            'explicit_dedup_v1' if explicit else 'verbatim'),
        paper_prompt_verbatim=not explicit,
        mistake_dedup_rule=DEDUP_RULE if explicit else None)


def prediction_event(parsed, field):
    """Serialize decisions without presenting completion evidence as user speech.

    The paper specifies the prompts, but not this success-message mapping.
    Mistake feedback is preserved verbatim for official text metrics.
    """
    if not parsed[field]:
        return None
    if field == 'completed':
        return 'Success: Step complete.'
    return 'Feedback: ' + parsed['feedback']


def observed_frame_indices(start, requested, fps, count, sample_fps, max_frames=0):
    """Sample on a timestamp grid (also accurate for fractional source FPS)."""
    first = math.ceil(start * fps)
    current = min(count - 1, math.floor(requested * fps))
    indices = sorted({max(first, min(current, math.floor((start + tick / sample_fps) * fps)))
                      for tick in range(math.floor((requested - start) * sample_fps) + 1)
                      if start + tick / sample_fps <= requested})
    if first > current:
        return []
    if not indices or indices[-1] != current:
        indices.append(current)
    if max_frames and len(indices) > max_frames:
        indices = ([indices[round(i * (len(indices) - 1) / (max_frames - 1))]
                    for i in range(max_frames)] if max_frames > 1 else [current])
    return indices


def add_data_arguments(p):
    """Shared dataset selection and output lifecycle arguments."""
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--overwrite', action='store_true',
                   help='Allow an existing output directory; replace files produced by this run')
    p.add_argument('--continue', dest='continue_run', action='store_true',
                   help='Reuse output directory; rerun the last started video and continue, preserving earlier predictions')
    p.add_argument('--video-ids', nargs='+')
    p.add_argument('--start-video-id', help='Start at this video (inclusive), in annotation order; use --limit 0 for all remaining videos')
    p.add_argument('--limit', type=int, default=1)
    p.add_argument('--max-seconds', type=float, default=0, help='Absolute video cutoff, 0 = all')


def add_visual_arguments(p, include_frame_limit=True):
    """Visual prefix and generation budgets shared by model backends."""
    p.add_argument('--sample-fps', type=float, default=1)
    if include_frame_limit:
        p.add_argument('--max-frames', type=int, default=32, help='0 = complete observed step prefix; positive = uniform frame cap')
    if include_frame_limit:
        p.add_argument('--save-input-frames', action='store_true',
                       help='Save input PNGs for inspection; reuse cached frames (default: metadata only)')
    p.add_argument('--max-side', type=int, default=448, help='Maximum image side; preserve aspect ratio without upscaling')
    p.add_argument('--max-new-tokens', type=int, default=0, help='0 = EOS-only generation; positive = token cap')


def resize_frame(rgb, max_side):
    """Preserve aspect ratio without upscaling, as in the Qwen input path."""
    from PIL import Image
    image = Image.fromarray(rgb)
    image.thumbnail((max_side, max_side))
    return image


def logged_frame(image, *, output_dir, video_path, video_id, index, fps, max_side, save_frames):
    """Describe a decoded input frame, optionally retaining its PNG for inspection."""
    entry = {'type': 'image', 'video': str(video_path.resolve()),
             'frame_index': index, 'timestamp_seconds': index / fps,
             'max_side': max_side, 'resize_policy': 'aspect_ratio_thumbnail_no_upscale',
             'width': image.width, 'height': image.height}
    if save_frames:
        frame_path = output_dir / 'model_input_frames' / video_id / f'max_side_{max_side}' / f'{index:09d}.png'
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        if not frame_path.exists():
            image.save(frame_path)
        entry['image'] = str(frame_path.relative_to(output_dir))
    return entry


def configure_generation(generation, token_limit):
    """Remove inherited length/time budgets; keep the model's EOS termination."""
    import sys
    generation.max_new_tokens = token_limit or None
    # Transformers requires an integer max_length. This sentinel disables its
    # default 20-token budget without allocating a buffer of this size.
    generation.max_length = sys.maxsize
    generation.max_time = None
    generation.min_length = 0
    generation.min_new_tokens = None
    generation.forced_eos_token_id = None


def generation_limits(token_limit):
    import sys
    return {'max_new_tokens': token_limit or None, 'max_length': sys.maxsize}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(p)
    p.add_argument('--model-path', default='/datasets/Hf_model/Qwen3-VL-2B-Instruct')
    p.add_argument('--interval', type=float, default=5, help='Query cadence in seconds; paper turn-based baseline: 5 seconds')
    p.add_argument('--mistake-prompt', choices=('detailed', 'simple'), default='detailed',
                   help='Appendix D: detailed for Qwen3-VL/Qwen3.5/Gemini; simple for older baselines')
    add_feedback_arguments(p)
    add_visual_arguments(p)
    p.add_argument('--thinking', choices=('default', 'on', 'off'), default='off',
                   help='Chat-template thinking mode: default = omit the switch; on/off = explicit '
                        'enable_thinking (requires template support). Default: off, as before')
    p.add_argument('--device-map', default='cuda:0',
                   help='Process-visible device (e.g. cuda:0 with CUDA_VISIBLE_DEVICES=1), or auto')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    template_kwargs = ({} if a.thinking == 'default'
                       else {'enable_thinking': a.thinking == 'on'})
    if (not all(math.isfinite(v) for v in (a.interval, a.sample_fps, a.max_seconds))
            or min(a.interval, a.sample_fps) <= 0 or a.max_seconds < 0
            or a.max_frames < 0 or a.max_side < 32 or a.limit < 0 or a.max_new_tokens < 0):
        p.error('Invalid sampling parameters')
    samples = load_samples(a.data_root, a.video_ids, a.limit, a.start_video_id)
    results = []
    if a.continue_run:
        samples, results = continuation_state(a.output_dir, samples)
    for s in samples:
        if not recipe_steps(s):
            raise ValueError(f"No instructions: {s['video_id']}")
    import cv2
    a.output_dir.mkdir(parents=True, exist_ok=a.overwrite or a.continue_run)
    setup_diagnostics(a.output_dir)
    LOGGER.info('RUN pid=%s model=%s device_map=%s CUDA_VISIBLE_DEVICES=%s max_new_tokens=%s thinking=%s',
                os.getpid(), a.model_path, a.device_map, os.environ.get('CUDA_VISIBLE_DEVICES'),
                a.max_new_tokens, a.thinking)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(feedback_history_policy='current_step_last_60s_exact_text_dedup_latest',
                  feedback_history_window_seconds=60,
                  protocol='per_recipe_step', reference='arXiv:2606.09547v2',
                  input_image_policy='aspect_ratio_thumbnail', output_length_policy='eos_only' if not a.max_new_tokens else 'token_cap',
                  context_frame_limit=a.max_frames or None,
                  success_message_policy='fixed_confirmation_reason_logged_only',
                  response_format='YES_NO', enable_thinking=template_kwargs.get('enable_thinking'),
                  chat_template_kwargs=template_kwargs, paper_interval_seconds=5,
                  interval_matches_paper=(a.interval == 5), trained_on_ego_comist=False)
    config.update(feedback_prompt_config(a))
    save_json(a.output_dir / 'config.json', config)
    if not a.dry_run:
        with diagnostic_stage('import_model_dependencies'):
            import transformers
            import torch
            from transformers import AutoProcessor, AutoModelForImageTextToText
        # Select the multimodal architecture from config.json, not the directory name.
        with diagnostic_stage('load_model', path=a.model_path):
            model = AutoModelForImageTextToText.from_pretrained(
                a.model_path, dtype='auto', device_map=a.device_map,
                attn_implementation='sdpa', local_files_only=True).eval()
        with diagnostic_stage('load_processor'):
            processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True)
        config.update(transformers_version=transformers.__version__, torch_version=torch.__version__,
                      model_class=type(model).__name__, processor_class=type(processor).__name__,
                      model_type=model.config.model_type)
        save_json(a.output_dir / 'config.json', config)
        generation = copy.deepcopy(model.generation_config)
        generation.do_sample = False
        generation.temperature = generation.top_p = generation.top_k = None
        configure_generation(generation, a.max_new_tokens)

    for sample in samples:
        video_id = sample['video_id']
        with diagnostic_stage('open_video', video_id=video_id):
            cap = cv2.VideoCapture(str(a.data_root / 'videos' / f'{video_id}.MP4'))
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
                raise ValueError(f'Invalid video: {video_id}')
            duration = count / fps
            cutoff = min(duration, a.max_seconds) if a.max_seconds else duration
            steps = recipe_steps(sample)
            result = {'video_id': video_id, 'pred_texts': [], 'pred_timestamps': []}
            with ((a.output_dir / f'{video_id}.jsonl').open('w') as log,
                  (a.output_dir / f'{video_id}.model_inputs.jsonl').open('w') as input_log):
                for step_id, step in enumerate(steps):
                    start = step['start']
                    end = min(steps[step_id + 1]['start'] if step_id + 1 < len(steps) else duration, cutoff)
                    if start >= cutoff:
                        break
                    # Injected instruction, not model output. Instruct: matches official parser.
                    if not a.dry_run:
                        result['pred_texts'].append('Instruct: ' + step['instruction'])
                        result['pred_timestamps'].append(start)
                    recent = []
                    turn = 1
                    # Stop at the next annotated instruction, not the hidden success label.
                    while start + turn * a.interval < end:
                        requested = start + turn * a.interval
                        indices = observed_frame_indices(start, requested, fps, count, a.sample_fps, a.max_frames)
                        content, timestamps, logged_content = [], [], []
                        with diagnostic_stage('decode_frames', video_id=video_id, step_id=step_id, timestamp=requested, frames=len(indices)):
                            for index in indices:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                                ok, frame = cap.read()
                                if not ok:
                                    raise RuntimeError(f'Cannot decode {video_id}, frame {index}')
                                image = resize_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), a.max_side)
                                logged_content += [
                                    {'type': 'text', 'text': f'Frame {index/fps:.3f}s'},
                                    logged_frame(image, output_dir=a.output_dir,
                                                 video_path=a.data_root / 'videos' / f'{video_id}.MP4',
                                                 video_id=video_id, index=index, fps=fps,
                                                 max_side=a.max_side, save_frames=a.save_input_frames)]
                                timestamps.append(index / fps)
                                content += [{'type': 'text', 'text': f'Frame {index/fps:.3f}s'},
                                            {'type': 'image', 'image': image}]
                                event = None
                        recent = feedback_context(recent, requested)
                        for stage, field in [('completion', 'completed'), ('mistake', 'mistake')]:
                            prompt = prompt_for(stage, step['instruction'], requested, recent, a.mistake_prompt,
                                                explicit_dedup=a.feedback_dedup_rule == 'explicit')
                            messages = inference_messages(content, prompt, step['instruction'], recent,
                                                          assistant_feedback=a.assistant_feedback)
                            input_log.write(json.dumps({
                                'video_id': video_id, 'step_id': step_id,
                                'timestamp': requested, 'stage': stage,
                                'messages': inference_messages(logged_content, prompt, step['instruction'], recent,
                                                               assistant_feedback=a.assistant_feedback),
                            }, ensure_ascii=False) + '\n')
                            input_log.flush()
                            raw, error, parsed = '', None, None
                            generated_tokens, hit_token_limit = None, None
                            began = time.monotonic()
                            if not a.dry_run:
                                with diagnostic_stage('prepare_inputs', video_id=video_id, step_id=step_id, timestamp=requested, stage=stage):
                                    inputs = processor.apply_chat_template(
                                        messages,
                                        tokenize=True, add_generation_prompt=True, return_dict=True,
                                        return_tensors='pt', **template_kwargs).to(model.device)
                                input_diagnostics(inputs, torch)
                                with diagnostic_stage('generate', video_id=video_id, step_id=step_id,
                                                      timestamp=requested, stage=stage):
                                    with torch.inference_mode():
                                        ids = model.generate(**inputs, generation_config=generation,
                                                             do_sample=False, num_beams=1,
                                                             **generation_limits(a.max_new_tokens))
                                output_ids = ids[:, inputs.input_ids.shape[1]:]
                                generated_tokens = output_ids.shape[1]
                                eos_ids = generation.eos_token_id
                                eos_ids = ([eos_ids] if isinstance(eos_ids, int) else eos_ids) or []
                                ended_with_eos = bool(generated_tokens and output_ids[0, -1].item() in eos_ids)
                                hit_token_limit = bool(a.max_new_tokens and generated_tokens >= a.max_new_tokens and not ended_with_eos)
                                raw = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
                                try:
                                    parsed = check_response(raw, field)
                                except (ValueError, TypeError, IndexError) as exc:
                                    error = str(exc)
                                if parsed and parsed[field]:
                                    event = prediction_event(parsed, field)
                            log.write(json.dumps({'step_id': step_id, 'instruction': step['instruction'],
                                'timestamp': requested, 'frame_timestamps': timestamps, 'stage': stage,
                                'prompt': prompt, 'raw_response': raw, 'parsed': parsed,
                                'parse_error': error, 'accepted': event,
                                'generated_tokens': generated_tokens, 'hit_token_limit': hit_token_limit,
                                'latency_seconds': time.monotonic()-began})+'\n')
                            log.flush()
                            # Only confirmed completion skips mistake detection; parse errors stay unknown.
                            if stage == 'completion' and parsed is not None and parsed[field]:
                                break
                        if event:
                            result['pred_texts'].append(event)
                            result['pred_timestamps'].append(requested)
                            if event.startswith('Feedback:'):
                                recent.append({'time': requested, 'feedback': parsed['feedback'].strip()})
                        print(f'{video_id} step={step_id} {requested:.2f}s: {event or "None"}', flush=True)
                        save_json(a.output_dir / f'{video_id}.prediction.json', result)
                        if event and event.startswith('Success:'):
                            break
                        turn += 1
            results.append(result)
            save_json(a.output_dir / 'predictions.json', results)
        finally:
            cap.release()


if __name__ == '__main__':
    main()
