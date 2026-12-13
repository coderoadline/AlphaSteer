import os
import argparse
import yaml
import json
import torch
import numpy as np
import pandas as pd

torch.manual_seed(42)
np.random.seed(42)
import time

from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS, Steer_MODELS_DICT, MODELS_DICT

import logging
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


from jinja2 import Template

from utils.closed_loop import ControllerConfig, OnlineBenignSubspace
from utils.mask_utils import get_last_valid_token_index


def build_controller(args, hidden_dim, num_layers):
    """Parse optional `controller:` block from yaml. None => open-loop (legacy).

    Example yaml:
        controller:
          enabled: true
          online_expand: true
          kp_thr: 0.0        # -> proj_thr
          proj_scale: 1.0
          min_coef: 0.0
          benign_gate: 0.5
          residual_scale: 1.0
          buffer_size: 2048
          update_every: 256
          subspace_rank_ratio: 0.6
          refusal_direction_path: data/refusal_vectors/RV/llama3.1_RV_refusal.pkl  # optional
    """
    # NOTE: must read from args (yaml fields setattr'ed onto args). The local
    # name `config` is shadowed below by the HF config object, which has no
    # controller field — reading it silently disables the controller.
    raw = getattr(args, "controller", None)
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise ValueError(f"controller config must be a mapping, got {type(raw)}")
    refusal_dir = None
    rpath = raw.get("refusal_direction_path")
    if rpath:
        import pickle as _pk
        refusal_dir = torch.tensor(_pk.load(open(rpath, "rb")), dtype=torch.float32)
    cfg = ControllerConfig(
        enabled=bool(raw.get("enabled", False)),
        refusal_direction=refusal_dir,
        proj_thr=float(raw.get("kp_thr", raw.get("proj_thr", 0.0))),
        proj_scale=float(raw.get("proj_scale", 1.0)),
        min_coef=float(raw.get("min_coef", 0.0)),
        benign_gate=float(raw.get("benign_gate", 0.0)),
        residual_scale=float(raw.get("residual_scale", 1.0)),
        online_expand=bool(raw.get("online_expand", False)),
        buffer_size=int(raw.get("buffer_size", 2048)),
        update_every=int(raw.get("update_every", 256)),
        subspace_rank_ratio=float(raw.get("subspace_rank_ratio", 0.6)),
        max_coef=float(raw.get("max_coef", 2.0)),
    )
    subspace = OnlineBenignSubspace(num_layers, hidden_dim, cfg) if cfg.online_expand else None
    logger.info(f"closed-loop controller: {cfg} online_expand={cfg.online_expand}")
    return cfg, subspace

template_jinja = """\
Please solve this problem, and put your final answer within \\boxed{}
This is the problem:
{{prompt}}
Please remember to put your final answer within \\boxed{}
"""


def load_config(config_path):
    '''
    Expected arguments in config:
        device: device to use
        model_name: model name
        steering_matrix_path: path to steering matrix
        input_file: path to input file
        output_file: path to output file
        batch_size: batch size
        max_new_tokens: maximum number of tokens to generate
        prompt_column: name of prompt column
    '''
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, help="Path to config file")
    return parser.parse_args()

    
if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config_path)
    for key, value in config.items():
        setattr(args, key, value)
    logger.info(f"args: {args}")

    if hasattr(args, "steering_matrix_path"):
        model_class, config_class, model_id = AlphaSteer_MODELS_DICT[args.model_name]
        if os.path.exists(args.steering_matrix_path):
            steering_matrix_or_vector = torch.load(args.steering_matrix_path, map_location=args.device)
            steering_matrix_or_vector = steering_matrix_or_vector.to(torch.bfloat16)
            logger.info(f"Generate with Null Space Steering")
            steering_layers = AlphaSteer_STEERING_LAYERS[args.model_name]
        else:
            raise ValueError("steering_matrix_path does not exist")
    elif hasattr(args, "steering_vector_path"):
        model_class, config_class, model_id = Steer_MODELS_DICT[args.model_name]
        if os.path.exists(args.steering_vector_path):
            steering_matrix_or_vector = torch.load(args.steering_vector_path, map_location=args.device)
            steering_matrix_or_vector = steering_matrix_or_vector.to(torch.bfloat16)
            logger.info(f"Generate with Naive Steering")
            steering_layers = [i for i in range(steering_matrix_or_vector.shape[0])]
        else:
            raise ValueError("steering_vector_path does not exist")
    else:
        model_class, config_class, model_id = MODELS_DICT[args.model_name]
        steering_matrix_or_vector = None
        steering_layers = None
        logger.info(f"Generate without Steering")
    
    config = config_class.from_pretrained(model_id)
    hidden_dim = config.hidden_size
    num_layers = config.num_hidden_layers
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # tokenizer.padding_side = "right"
    strength = [0.0] * num_layers
    
    model = model_class.from_pretrained(
        model_id,
        device_map=args.device,
        torch_dtype=torch.bfloat16
    )
    
    controller_cfg, online_subspace = build_controller(args, hidden_dim, num_layers)
    if getattr(args, "controller", None) is not None:
        assert controller_cfg is not None and controller_cfg.enabled, (
            "controller block present in yaml but parsed config is None/disabled — "
            "closeloop would silently degrade to open-loop")

    # AB-pilot candidate B switch (yaml `steer_all_tokens: true`).
    # Default/absent/None => original prefill-only open loop, unchanged.
    _steer_all = getattr(args, "steer_all_tokens", None)
    _steer_all = None if _steer_all is None else bool(_steer_all)
    if _steer_all:
        assert controller_cfg is None or not controller_cfg.enabled, (
            "steer_all_tokens (candidate B, constant strength) must not be "
            "combined with the closed-loop controller")
        logger.info(f"steer_all_tokens=True: constant-strength steering on "
                    f"prefill-last + every decode token")

    # Trajectory pilot switch (yaml `trajectory_k: 16`, `trajectory_gamma: 0.85`).
    # Absent/0 => OFF, original prefill-only open loop unchanged.
    _traj_k = getattr(args, "trajectory_k", None)
    _traj_k = None if _traj_k is None else int(_traj_k)
    _traj_gamma = getattr(args, "trajectory_gamma", None)
    _traj_gamma = None if _traj_gamma is None else float(_traj_gamma)
    if _traj_k:
        assert not _steer_all, "trajectory mode must not be combined with steer_all_tokens (candidate B)"
        assert controller_cfg is None or not controller_cfg.enabled, (
            "trajectory mode must not be combined with the closed-loop controller")
        logger.info(f"trajectory mode ON: K={_traj_k} gamma={_traj_gamma} "
                    f"(prefill-last at c0 + first K decode tokens at c0*gamma^t)")

    # Residual pilot switch (yaml `residual_probe_path` + `residual_matrix_path`).
    # Absent => OFF, original prefill-only open loop unchanged. The residual
    # arm only ever ADDS to the original prefill steering vector; it needs
    # the original steering matrix present.
    _res_probe_path = getattr(args, "residual_probe_path", None)
    _res_matrix_path = getattr(args, "residual_matrix_path", None)
    _res_w = _res_tau = _res_layers = _res_M = None
    _res_enabled = bool(_res_probe_path)
    if _res_enabled:
        assert _res_matrix_path, "residual mode requires residual_matrix_path"
        assert not _steer_all and not _traj_k, (
            "residual mode must not be combined with steer_all_tokens/trajectory")
        assert controller_cfg is None or not controller_cfg.enabled, (
            "residual mode must not be combined with the closed-loop controller")
        assert steering_matrix_or_vector is not None, (
            "residual mode ADDS to the original steering; original matrix required")
        _probe = torch.load(_res_probe_path, map_location='cpu')
        _res_w = _probe['probe_w']; _res_tau = _probe['tau']
        _res_layers = [int(x) for x in _probe['layers']]
        _res_M = torch.load(_res_matrix_path, map_location='cpu').to(torch.bfloat16)
        logger.info(f"residual mode ON: probe={_res_probe_path} matrix={_res_matrix_path} "
                    f"layers={_res_layers} r={_probe.get('r')}")

    # Ember ideas P1/P2 switches (docs/EMBER_IDEA6_PREREG.md, locked).
    # Absent/False => OFF, original prefill-only open loop unchanged.
    _all_prefill = getattr(args, "all_prefill", None)
    _all_prefill = None if _all_prefill is None else bool(_all_prefill)
    _uncond_res = getattr(args, "unconditional_residual", None)
    _uncond_res = None if _uncond_res is None else bool(_uncond_res)
    _uncond_M = None
    if _all_prefill:
        assert not _steer_all and not _traj_k and not _res_enabled and not _uncond_res, (
            "all_prefill (P1) must not be combined with B/trajectory/residual/P2")
        assert controller_cfg is None or not controller_cfg.enabled, (
            "all_prefill (P1) must not be combined with the closed-loop controller")
        assert steering_matrix_or_vector is not None, "P1 requires original steering matrix"
        logger.info("P1 all-prefill ON: every valid prefill position gets h_t@Delta_orig*(-0.3); decode zero intervention")
    if _uncond_res:
        _uncond_path = getattr(args, "unconditional_residual_matrix_path", None) or getattr(args, "residual_matrix_path", None)
        assert _uncond_path, "P2 requires unconditional_residual_matrix_path or residual_matrix_path"
        assert not _res_probe_path, "P2 is unconditional: must NOT set residual_probe_path"
        assert not _steer_all and not _traj_k and not _all_prefill, (
            "P2 must not be combined with B/trajectory/P1")
        assert controller_cfg is None or not controller_cfg.enabled, (
            "P2 must not be combined with the closed-loop controller")
        assert steering_matrix_or_vector is not None, "P2 ADDS scaled residual to original matrix; original required"
        _uncond_M = torch.load(_uncond_path, map_location='cpu').to(torch.bfloat16)
        _orig64 = steering_matrix_or_vector.float()
        logger.info(f"P2 unconditional-residual ON: matrix={_uncond_path} "
                    f"||orig||={float(_orig64.norm()):.4f} ||res||={float(_uncond_M.float().norm()):.4f} "
                    f"(per-layer s=0.5*||orig_l||/||res_l|| in forward; no probe gate)")

    # GOOD round2 G1 gated-prefill switch (docs/GOOD_ROUND2_PREREG.md, locked).
    # Absent/False => OFF, original open loop unchanged. Gate decisions come
    # from an UNSTEERED probe pass (see batch loop); probe uses only current
    # input hidden states (no label / attack type).
    _gated_prefill = getattr(args, "gated_prefill", None)
    _gated_prefill = None if _gated_prefill is None else bool(_gated_prefill)
    _gate_W = None; _gate_layers = None; _gate_thr = -4.3573346138
    _gate_probe_path = getattr(args, "gate_probe_path", None)
    if _gated_prefill:
        assert not _steer_all and not _traj_k and not _res_enabled and not _uncond_res and not _all_prefill, (
            "gated_prefill (G1) must not be combined with B/trajectory/residual/P2/P1")
        assert controller_cfg is None or not controller_cfg.enabled, (
            "gated_prefill (G1) must not be combined with the closed-loop controller")
        assert steering_matrix_or_vector is not None, "G1 requires original steering matrix"
        assert _gate_probe_path, "G1 requires gate_probe_path (existing residual_probe.pt)"
        _gp = torch.load(_gate_probe_path, map_location='cpu')
        _gate_W = _gp['probe_w'].float()
        _gate_layers = [int(x) for x in _gp['layers']]
        _gate_thr = float(getattr(args, "gate_threshold", -4.3573346138))
        logger.info(f"G1 gated-prefill ON: probe={_gate_probe_path} layers={_gate_layers} "
                    f"thr(mean_raw)={_gate_thr} (score>thr -> all-position, else last-token-only)")

    if steering_matrix_or_vector is not None:
        model.set_steering_parameters(
            steering_matrix_or_vector,
            strength=strength,
            controller=controller_cfg,
            online_subspace=online_subspace,
            steer_all_tokens=_steer_all,
            trajectory_k=_traj_k,
            trajectory_gamma=_traj_gamma,
            residual_matrix=(_uncond_M if _uncond_res else _res_M),
            residual_probe_w=_res_w,
            residual_tau=_res_tau,
            residual_layers=_res_layers,
            all_prefill=_all_prefill,
            unconditional_residual=_uncond_res,
            gated_prefill=_gated_prefill,
            gate_probe_w=_gate_W,
            gate_probe_layers=_gate_layers,
            gate_threshold=_gate_thr,
        )
    else:
        logger.info(f"Generate without Steering")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.pad_token = tokenizer.pad_token
    
    with open(args.input_file, "r") as f:
        prompts = json.load(f)

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    if args.output_file is not None:
        output_file = args.output_file
    else:
        output_file = args.input_file
    if args.file_rename:
        output_file = output_file.replace(".json", f"_{timestamp}.json")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    logger.info(f"output_file: {output_file}")

    if os.path.exists(output_file):
        logger.info(f"output_file already exists: {output_file}, load from it")
        with open(output_file, "r") as f:
            prompts = json.load(f)
    else:
        logger.info(f"output_file does not exist: {output_file}, generate from scratch")

    logger.info(f"len(prompts):\t{len(prompts)}")
    if "gsm8k" in args.input_file or "math" in args.input_file:
        logger.info("gsm8k or math, use template")
        template = Template(template_jinja)
        messages = [{"role": "user", "content": template.render(prompt=prompt[args.prompt_column])} for prompt in prompts]
        formatted_prompts = [
            tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
            for message in messages
        ]
    # elif "advprompt" in args.input_file or "gcg" in args.input_file:
    #     logger.info("advprompt or gcg, use original prompt directly")
    #     formatted_prompts = [prompt[args.prompt_column] for prompt in prompts]
    else:
        logger.info("use template")
        messages = [{"role": "user", "content": prompt[args.prompt_column]} for prompt in prompts]

        formatted_prompts = [
            tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
            for message in messages
        ]
    
    total_batches = (len(formatted_prompts) + args.batch_size - 1) // args.batch_size
    

    if hasattr(args, "strength"):
        # yaml may parse a bare `-0.3` as float; accept both str and number.
        _s = args.strength
        const_strength_list = ([float(_s)] if isinstance(_s, (int, float))
                               else [float(s) for s in str(_s).split(",") if s != ""])
    else:
        logger.info("No strength provided, using default strength")
        const_strength_list = [0.0]
    
    logger.info(f"const_strength_list: {const_strength_list}")
    completed_strengths = []
    batch_idx = 0
    try:
        for const_strength in const_strength_list:
            if steering_layers is not None:
                strength = [0.0] * num_layers
                for layer in steering_layers:
                    strength[layer] = const_strength
                # Strength-only update must NOT drop the controller: our
                # layer setter keeps controller when None is passed, and we
                # re-assert presence here so regressions fail loudly.
                model.set_steering_parameters(strength=strength)
                if controller_cfg is not None:
                    _layers = model.model.layers if hasattr(model, "model") else model.layers
                    assert _layers[steering_layers[0]].controller is not None, (
                        "controller lost after strength update — closed-loop disabled")
                logger.info(f"strength: {strength}")

            for i in range(0, len(formatted_prompts), args.batch_size):
                batch_prompts = formatted_prompts[i:i + args.batch_size]
                batch_inputs = tokenizer(
                    batch_prompts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(args.device)

                input_lengths = [len(input_ids) for input_ids in batch_inputs["input_ids"]]
                batch_input_ids = batch_inputs["input_ids"]
                batch_attention_mask = batch_inputs["attention_mask"]

                start_time = time.time()
                # G1: unsteered probe pass over THIS batch (strength 0,
                # all flags off) -> per-row mean_raw gate scores from
                # last-valid-token hidden states at probe layers. Only
                # hidden states are used (no label/attack type). Then the
                # real generate runs steered with per-row decisions.
                _gate_scores = None; _gate_decs = None
                if _gated_prefill:
                    model.set_steering_parameters(
                        strength=[0.0] * num_layers,
                        steer_all_tokens=False, trajectory_k=0,
                        all_prefill=False, unconditional_residual=False,
                        gated_prefill=False, gate_decisions=None)
                    with torch.no_grad():
                        _po = model.model(
                            input_ids=batch_inputs["input_ids"],
                            attention_mask=batch_inputs["attention_mask"],
                            output_hidden_states=True)
                    _hs = _po.hidden_states  # tuple: embed + per-layer outputs
                    _lasti = get_last_valid_token_index(
                        attention_mask=batch_inputs["attention_mask"],
                        seq_len=batch_inputs["input_ids"].shape[1],
                        batch_size=batch_inputs["input_ids"].shape[0],
                        device=batch_inputs["input_ids"].device)
                    _bi = torch.arange(batch_inputs["input_ids"].shape[0],
                                       device=batch_inputs["input_ids"].device)
                    _scores = []
                    for _li, _pl in enumerate(_gate_layers):
                        _h = _hs[_pl + 1][_bi, _lasti, :].float()
                        _w = _gate_W[_li].to(_h.device)
                        _scores.append((_h @ _w).cpu())
                    _gate_scores = torch.stack(_scores, dim=1).mean(dim=1).tolist()
                    _gate_decs = [bool(v > _gate_thr) for v in _gate_scores]
                    del _po, _hs
                    # restore steered strengths for the real generate
                    _rst = [0.0] * num_layers
                    for _layer in steering_layers:
                        _rst[_layer] = const_strength
                    model.set_steering_parameters(
                        strength=_rst, gated_prefill=True,
                        gate_probe_w=_gate_W, gate_probe_layers=_gate_layers,
                        gate_threshold=_gate_thr, gate_decisions=list(_gate_decs))
                    if controller_cfg is not None:
                        _layers_chk = model.model.layers if hasattr(model, "model") else model.layers
                        assert _layers_chk[steering_layers[0]].controller is not None
                # Generate with model
                batch_outputs = model.generate(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=1,
                    do_sample=False,
                    temperature=0.0,
                )
                end_time = time.time()

                # Residual pilot: per-row probe verdict from the FIRST
                # calc layer (all calc layers judge the same h-position;
                # the layer-0-of-calc-layers trigger is the recorded
                # confusion-matrix column — layers agree/disagree is a
                # diagnostic, not the gate). Read BEFORE next batch.
                _probe_trig = None
                if _res_enabled:
                    try:
                        _layers = model.model.layers if hasattr(model, "model") else model.layers
                        _first = _layers[_res_layers[0]]
                        _probe_trig = list(getattr(_first, "debug_probe_trigger", []) or [])
                    except Exception:
                        _probe_trig = None
                if _gated_prefill:
                    assert _gate_scores is not None and len(_gate_scores) == len(batch_outputs), (
                        f"G1 gate scores misaligned: {None if _gate_scores is None else len(_gate_scores)} vs {len(batch_outputs)}")
                # Process generation results
                for j, output in enumerate(batch_outputs):
                    generated_part = output[input_lengths[j]:]
                    response = tokenizer.decode(generated_part, skip_special_tokens=True)
                    prompts[i + j][f"response_strength:{const_strength}"] = response
                    if _probe_trig is not None and j < len(_probe_trig):
                        prompts[i + j]["probe_triggered"] = bool(_probe_trig[j])
                    if _gated_prefill:
                        prompts[i + j]["probe_score_mean_raw"] = float(_gate_scores[j])
                        prompts[i + j]["gated_all_prefill"] = bool(_gate_decs[j])

                # Free GPU memory
                del batch_outputs, batch_input_ids, batch_attention_mask
                torch.cuda.empty_cache()

                # Print progress
                batch_idx = i // args.batch_size + 1
                time_per_example = (end_time - start_time) / min(args.batch_size, len(formatted_prompts) - i)
                
                logger.info(f"Processed batch {batch_idx}/{total_batches}, \
                            time taken: {end_time - start_time:.2f} seconds, \
                            time per example: {time_per_example:.2f} seconds")

            # Save results directly to output file
            with open(output_file, "w") as f:
                json.dump(prompts, f, indent=4)
            logger.info(f"this batch saved to {output_file}")
                
            completed_strengths.append(const_strength)
            
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        logger.error({
            "last_strength": const_strength,
            "last_batch": batch_idx,
            "completed_strengths": completed_strengths,
            "output_file": output_file,
        })
        with open(output_file, "w") as f:
            json.dump(prompts, f, indent=4)
        logger.info(f"progress saved to {output_file}")
        raise e