import json
import os
import pathlib

import deepspeed
import flash_attn
import torch
import transformers
from deepspeed import get_accelerator
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModel, Trainer
from transformers.trainer_utils import set_seed

from contextlib import nullcontext
from safetensors.torch import load_file

from ovis.model.configuration_ovis import OvisConfig
from ovis.model.modeling_ovis import Ovis, VisualTokenizer
from ovis.train.arguments import ModelArguments, TrainingArguments
from ovis.train.callback import MonitorCallback
from ovis.train.dataset.caption_dataset import CaptionDataset
from ovis.train.dataset.conversation_dataset import ConversationDataset
from ovis.train.dataset.multimodal_dataset import DataCollatorForMultimodalDataset
from ovis.util.constants import BEGIN_LINE, END_LINE
from ovis.util.utils import smart_unit, rank0_print, rankN_print, replace_torch_load_with_weights_only_false
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict


def load_model(model_args: ModelArguments, training_args: TrainingArguments):
    model, loading_info = Ovis.from_pretrained(
        training_args.ovis_pretrained_path,
        output_loading_info=True,
        trust_remote_code=True
    )
    rankN_print(BEGIN_LINE)
    rankN_print(f'Loading info of Ovis:\n{loading_info}')
    rankN_print(END_LINE)

    model.accepts_loss_kwargs = model_args.accepts_loss_kwargs
    if model_args.attn_implementation:
        model.llm.config._attn_implementation = model_args.attn_implementation
        model.visual_tokenizer.vit.config._attn_implementation = model_args.attn_implementation
    model.llm.config.use_cache = False
    model.config.use_cache = False
    rank0_print(BEGIN_LINE)
    rank0_print(f'model.config:\n{model.config}')
    rank0_print(END_LINE)

    return model


def load_data(model: Ovis, training_args: TrainingArguments):
    # construct data module
    if training_args.data_type == 'caption':
        train_dataset = CaptionDataset(model, training_args)
    elif training_args.data_type == 'conversation':
        train_dataset = ConversationDataset(model, training_args)
    else:
        raise ValueError(f'Invalid data type: {training_args.data_type}')

    # --- eval dataset (Option B) ---
    eval_name = None
    # (1) Prefer environment variable EVAL_DATA_NAME
    env_eval = os.getenv("EVAL_DATA_NAME", "").strip()
    if env_eval:
        eval_name = env_eval
    else:
        # (2) Try to map 'xxx_train' -> 'xxx_val' for each key in data_name
        for cand in [n.replace("_train", "_val") for n in training_args.data_name.split('|')]:
            if cand in dataset_info:
                eval_name = cand
                break

    eval_dataset = None
    if eval_name:
        if eval_name not in dataset_info:
            raise ValueError(f"eval key '{eval_name}' not found in {dataset_info_path}")
        einfo = dataset_info[eval_name]
        eformat = einfo['data_format']
        if eformat == 'caption':
            eval_dataset = CaptionDataset(eval_name, einfo, model, training_args)
        elif eformat == 'conversation':
            eval_dataset = ConversationDataset(eval_name, einfo, model, training_args)
        else:
            raise ValueError(f"Invalid data format `{eformat}` for dataset `{eval_name}`")

    data_module = dict(
        train_dataset=train_dataset,
        data_collator=DataCollatorForMultimodalDataset(model.text_tokenizer, training_args)
    )
    return data_module

def _validate_lora_adapter(dir_path: str, r_expected: int | None = None):
    """저장된 어댑터에 빈 텐서/짝 안맞는 A/B가 없는지 빠르게 점검"""
    import os, json, re
    cfg_p = os.path.join(dir_path, "adapter_config.json")
    wt_p  = os.path.join(dir_path, "adapter_model.safetensors")
    if not (os.path.exists(cfg_p) and os.path.exists(wt_p)):
        raise RuntimeError(f"[LoRA validate] missing files under {dir_path}")
    cfg = json.load(open(cfg_p))
    if r_expected is not None and int(cfg.get("r", -1)) != r_expected:
        print(f"[LoRA validate] WARNING: r in config ({cfg.get('r')}) != expected ({r_expected})")
    sd = load_file(wt_p)

    # A/B 페어 체크
    import re
    pat = re.compile(r"^(.*)\.(lora_[AB])\.weight$")
    groups = {}
    for k in sd.keys():
        m = pat.match(k)
        if not m: 
            continue
        prefix, which = m.group(1), m.group(2)
        groups.setdefault(prefix, {})[which] = k

    zero_tensors = []
    pair_mismatch = []
    for prefix, pair in groups.items():
        kA = pair.get("lora_A"); kB = pair.get("lora_B")
        if kA is None or kB is None:
            pair_mismatch.append((prefix, kA, kB))
            continue
        if sd[kA].numel() == 0 or sd[kB].numel() == 0:
            zero_tensors += [kA, kB]

    if pair_mismatch or zero_tensors:
        raise RuntimeError(
            f"[LoRA validate] bad adapter: pair_mismatch={len(pair_mismatch)}, zero_tensors={len(zero_tensors)}"
        )
    print("[LoRA validate] OK: no zero-sized tensors and all A/B pairs present.")



def train(model_args: ModelArguments, training_args: TrainingArguments):
    # save args to checkpoint dir
    with training_args.main_process_first(local=False):
        if training_args.process_index == 0:
            def args2dict(args):
                return {k: str(v) for k, v in args.__dict__.items()}

            args_log = json.dumps(dict(
                model_args=args2dict(model_args),
                training_args=args2dict(training_args)
            ), ensure_ascii=False, indent=2)
            print(args_log)
            os.makedirs(training_args.output_dir, exist_ok=True)
            with open(os.path.join(training_args.output_dir, 'model_training_args.json'), 'w',
                      encoding='utf-8') as f:
                f.write(args_log + '\n')

    # load model & data
    model = load_model(model_args, training_args)

    # === LoRA attach (enabled when "lora" appears in --train_modules) ===
    use_lora = any(x.strip().split(':')[0] == 'lora' for x in training_args.train_modules.split('|'))
    if use_lora:
        r = int(os.getenv('LORA_R', '32'))
        alpha = int(os.getenv('LORA_ALPHA', '32'))
        dropout = float(os.getenv('LORA_DROPOUT', '0.05'))
        # targets = [t.strip() for t in os.getenv('LORA_TARGET', 'q_proj,k_proj,v_proj,up_proj,down_proj').split(',') if t.strip()]
        targets = [t.strip() for t in os.getenv('LORA_TARGET', 'q_proj,k_proj,v_proj,o_proj,up_proj,down_proj,gate_proj').split(',') if t.strip()]
        lcfg = LoraConfig(
            r=r, lora_alpha=alpha, lora_dropout=dropout, bias='none',
            task_type=TaskType.CAUSAL_LM, target_modules=targets
        )
        try:
            model.llm = get_peft_model(model.llm, lcfg)
            try:
                model.llm.print_trainable_parameters()
            except Exception:
                pass
        except AttributeError:
            model = get_peft_model(model, lcfg)

    # select train modules, support different learning rate for different modules
    model.requires_grad_(False)
    parameters = []
    for module_name_lr in training_args.train_modules.split('|'):
        module_name_lr = module_name_lr.replace(' ', '').split(':')
        module_lr = training_args.learning_rate
        if len(module_name_lr) == 2:
            module_name, module_lr = module_name_lr[0], float(module_name_lr[1])
        elif len(module_name_lr) == 1:
            module_name = module_name_lr[0]
        else:
            raise ValueError
        match module_name:
            case 'all':
                module = model
            case 'llm':
                module = model.llm
            case 'visual_tokenizer':
                module = model.visual_tokenizer
            case 'visual_tokenizer.head':
                module = model.visual_tokenizer.head
            case 'visual_tokenizer.vit':
                module = model.visual_tokenizer.vit
            case 'visual_tokenizer.vit.last_block':
                module = model.visual_tokenizer._get_last_block()
            case 'vte':
                module = model.vte
            case 'lora':
                # Only train LoRA parameters
                try:
                    named = model.llm.named_parameters()
                except Exception:
                    named = model.named_parameters()
                lora_params = [p for n, p in named if 'lora_' in n]
                for p in lora_params:
                    p.requires_grad = True
                parameters.append({'params': lora_params, 'lr': module_lr})
                continue
            case _:
                raise ValueError(f'Invalid train module name: {module_name}')
        module.requires_grad_(True)
        parameters.append({'params': module.parameters(), 'lr': module_lr})

    optimizer = torch.optim.AdamW(parameters, lr=training_args.learning_rate, weight_decay=training_args.weight_decay)

    rank0_print(BEGIN_LINE)
    rank0_print('Parameters to train:')
    param_lr_mapping = {}
    for group in optimizer.param_groups:
        lr = group['lr']
        for param in group['params']:
            param_lr_mapping[param] = lr
    rank0_print(f'LLM\'s attn implementation: {model.llm.config._attn_implementation}')
    rank0_print(
        f'ViT\'s attn implementation: {model.visual_tokenizer.vit.config._attn_implementation}'
    )
    rank0_print(END_LINE)

    # construct data module
    datasets = []
    dataset_info_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     f'dataset/{training_args.data_info_version}.json')
    with open(dataset_info_path, 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)
    for name in training_args.data_name.split('|'):
        info = dataset_info[name]
        data_format = info['data_format']
        if data_format == 'caption':
            dataset = CaptionDataset(name, info, model, training_args)
        elif data_format == 'conversation':
            dataset = ConversationDataset(name, info, model, training_args)
        else:
            raise ValueError(f'Invalid data format `{data_format}` for dataset `{name}`')
        datasets.append(dataset)

    # --- eval dataset (Option B) ---
    eval_name = None
    # (1) Prefer environment variable EVAL_DATA_NAME
    env_eval = os.getenv("EVAL_DATA_NAME", "").strip()
    if env_eval:
        eval_name = env_eval
    else:
        # (2) Try to map 'xxx_train' -> 'xxx_val' for each key in data_name
        for cand in [n.replace("_train", "_val") for n in training_args.data_name.split('|')]:
            if cand in dataset_info:
                eval_name = cand
                break

    eval_dataset = None
    if eval_name:
        if eval_name not in dataset_info:
            raise ValueError(f"eval key '{eval_name}' not found in {dataset_info_path}")
        einfo = dataset_info[eval_name]
        eformat = einfo['data_format']
        if eformat == 'caption':
            eval_dataset = CaptionDataset(eval_name, einfo, model, training_args)
        elif eformat == 'conversation':
            eval_dataset = ConversationDataset(eval_name, einfo, model, training_args)
        else:
            raise ValueError(f"Invalid data format `{eformat}` for dataset `{eval_name}`")

    data_module = dict(
        train_dataset=ConcatDataset(datasets),
        data_collator=DataCollatorForMultimodalDataset(model.text_tokenizer)
    )

    if eval_dataset is not None:
        data_module['eval_dataset'] = eval_dataset


    # train
    trainer = Trainer(
        model=model,
        args=training_args,
        callbacks=[MonitorCallback],
        **data_module
    )
    rankN_print(BEGIN_LINE)
    rankN_print(f'model_accepts_loss_kwargs: {trainer.model_accepts_loss_kwargs}')
    rankN_print(END_LINE)
    rankN_print(BEGIN_LINE)
    rankN_print('Dataset sample tensor:')
    rankN_print(data_module['train_dataset'][0])
    rankN_print(END_LINE)
    rankN_print(BEGIN_LINE)
    rankN_print('Dataset sample input_ids decoding:')
    rankN_print(model.text_tokenizer.decode([x for x in data_module['train_dataset'][0]['input_ids'] if x >= 0]))
    rankN_print(END_LINE)
    rankN_print(BEGIN_LINE)
    rankN_print('Dataset sample labels decoding:')
    rankN_print(model.text_tokenizer.decode([x for x in data_module['train_dataset'][0]['labels'] if x >= 0]))
    rankN_print(END_LINE)
    rankN_print(BEGIN_LINE)
    rankN_print(f'#param of model: {smart_unit(model.num_parameters())}')
    rankN_print(f'#param of llm: {smart_unit(model.llm.num_parameters())}')
    rankN_print(f'#param of vit: {smart_unit(model.visual_tokenizer.vit.num_parameters())}')
    rankN_print(f'#param of vte: {smart_unit(model.vte.weight.numel())}')
    rankN_print(f'#dtype of model: {model.dtype}')
    rankN_print(f'#dtype of llm: {model.llm.dtype}')
    rankN_print(f'#dtype of vit: {model.visual_tokenizer.vit.dtype}')
    rankN_print(f'#dtype of vte: {model.vte.weight.dtype}')
    rankN_print(END_LINE)
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    # save only LoRA adapter if active
    try:
        target = getattr(model, 'llm', model)
        is_peft = ('peft' in type(target).__module__)
        if is_peft and training_args.should_save:
            out_dir = os.path.join(training_args.output_dir, 'lora_adapter')
            os.makedirs(out_dir, exist_ok=True)

            # 1) LoRA 파라미터 목록
            lora_params = [p for n, p in target.named_parameters() if 'lora_' in n]

            # 2) deepspeed가 초기화되어 있으면 GatheredParameters 문맥으로 모두 모음
            if deepspeed.is_initialized() and len(lora_params) > 0:
                ctx = deepspeed.zero.GatheredParameters(lora_params, modifier_rank=0)
            else:
                ctx = nullcontext()

            # 3) rank0에서만 저장 + state_dict는 반드시 peft util로 수집본 사용
            with ctx:
                state = get_peft_model_state_dict(target)  # 모든 LoRA 텐서를 한 벌로 수집
                if training_args.process_index == 0:
                    target.save_pretrained(
                        out_dir, state_dict=state, safe_serialization=True
                    )
                    # 4) 무결성 검증(빈 텐서/짝 불일치 검사)
                    #    r_expected는 학습 설정(LORA_R 환경변수)와 맞추면 더 엄격히 검증 가능
                    r_expected = int(os.getenv('LORA_R', '32'))
                    _validate_lora_adapter(out_dir, r_expected=r_expected)
                    print(f"[LoRA saved] {out_dir}")
    except Exception as _e:
        rank0_print(f'peft save_pretrained (gather+validate) failed: {_e}')

    # save model
    model.llm.config.use_cache = True
    model.config.use_cache = True
    trainer.save_model()


if __name__ == '__main__':
    replace_torch_load_with_weights_only_false()
    parser = transformers.HfArgumentParser(
        (ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()
    train(model_args, training_args)
