"""Run LIBERO sequences with a manual or agent weight choice every ten steps."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import evaluate_heldout as visual
from evaluate_physical_heldout import TARGETS, get_baseline, setup_task, task_record
from evaluate_ricl_visual_supervisor import POWERS, collect_candidates, decision_image, infer, physical_state


DECISION_STEPS = 10
DECISION_PREFIX = "@@RICL_DECISION "
FINISHED_PREFIX = "@@RICL_FINISHED "


def publish(prefix, payload):
    print(prefix + json.dumps(payload, allow_nan=False, separators=(",", ":")), flush=True)


def rollout(env, initial, state, instruction, reference, policy, target, max_steps):
    import jax

    protocol = visual.protocol
    obs, seed = protocol.reset_episode(env, initial, state, reference)
    policy._rng = jax.random.key(seed)
    steps = 0
    success = bool(env.check_success())
    done = False
    history = []
    gripper = float(reference["LIBERO_DUMMY_ACTION"][-1])
    while not success and not done and steps < max_steps:
        query = protocol.observation(obs, instruction, reference)
        inputs, candidates = collect_candidates(policy, query)
        picture = io.BytesIO()
        decision_image(picture, env, obs, inputs, candidates)
        valid_choices = [label for label in POWERS if candidates[label]["valid"]] or ["hold"]
        publish(DECISION_PREFIX, {
            "state": state, "step": steps, "instruction": instruction, "candidates": candidates, "valid_choices": valid_choices,
            "image": base64.b64encode(picture.getvalue()).decode("ascii"),
        })
        decision = json.loads(sys.stdin.readline())
        label = decision["choice"]
        if decision["step"] != steps or label not in valid_choices:
            raise ValueError(f"Invalid supervisor choice for step {steps}: {decision}")
        if label == "hold":
            actions = [[0.0] * 6 + [gripper]] * DECISION_STEPS
        else:
            actions = candidates[label]["actions"]
        segment = {"step": steps, "choice": label, "reason": decision["reason"],
                   "before": physical_state(env, obs, target), "reused_action_tail": False}
        history.append(segment)
        for index in range(min(DECISION_STEPS, max_steps - steps)):
            if index == protocol.REPLAN_STEPS and label != "hold":
                query = protocol.observation(obs, instruction, reference)
                inputs = policy.retrieve(query.copy())
                updated, valid = infer(policy, query, inputs, POWERS[label])
                if valid:
                    actions = actions[:index] + updated[:DECISION_STEPS - index].tolist()
                else:
                    segment["reused_action_tail"] = True
            command = actions[index]
            gripper = float(command[-1])
            obs, _, done, _ = env.step(command)
            steps += 1
            success = bool(env.check_success())
            if success or done:
                break
        segment["after"] = physical_state(env, obs, target)
        segment["end_step"] = steps
    return {"state": state, "seed": seed, "success": success, "control_steps": steps, "decisions": history}


def run(args):
    args.base, args.baseline = args.base.resolve(), args.baseline.resolve()
    settings = task_record(get_baseline(args.baseline, args.base), args.task)
    if len(set(args.states)) != len(args.states) or any(not 0 <= state < settings["n_initial_states"] for state in args.states):
        raise ValueError("Initial state is outside the benchmark task")
    reference, cache, suite, task, demos = setup_task(args.baseline, args.base, args.baseline, settings)
    initial = visual.state_array(suite, settings["task_id"])
    baseline = {row["initial_state"]: row for row in settings["episodes"]}
    env, instruction = reference["_get_libero_env"](task, reference["LIBERO_ENV_RESOLUTION"], 7)
    try:
        policy = visual.make_task_policy(args.base, cache, demos)
        for state in args.states:
            result = rollout(env, initial[state], state, instruction, reference, policy, TARGETS[args.task][1],
                             settings["max_control_steps"])
            result.update(task=args.task, instruction=instruction, decision_steps=DECISION_STEPS, original=baseline[state])
            publish(FINISHED_PREFIX, result)
    finally:
        env.close()


def relay_worker(output, host, remote_command, expected_states=None, worker_id=None, agent=None):
    if agent is not None:
        from ricl_weight_agent import HISTORY_LENGTH

    remote = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_command]
    log_path = output / ("worker.log" if worker_id is None else f"worker-{worker_id}.log")
    ended = set()
    issued = {}
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(remote, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", bufsize=1) as worker:
            try:
                for line in worker.stdout:
                    if line.startswith(DECISION_PREFIX):
                        packet = json.loads(line[len(DECISION_PREFIX):])
                        step = packet["step"]
                        state = packet.get("state")
                        if expected_states is not None and (state not in expected_states or state in ended):
                            raise RuntimeError(f"Unexpected state {state} on worker {worker_id}")
                        directory = output if expected_states is None else output / f"state-{state:02d}"
                        directory.mkdir(exist_ok=True)
                        path = directory / f"choice-{step:03d}.json"
                        packet_path = directory / f"step-{step:03d}.json"
                        picture_path = directory / f"step-{step:03d}.png"
                        picture = base64.b64decode(packet.pop("image"))
                        if path.is_file():
                            if visual.read_json(packet_path) != packet:
                                raise RuntimeError(f"Retry changed the reviewed candidates at state {state}, step {step}")
                            if agent is not None and picture_path.read_bytes() != picture:
                                raise RuntimeError(f"Retry changed the reviewed image at state {state}, step {step}")
                        else:
                            picture_path.write_bytes(picture)
                            visual.protocol.write_json(packet_path, packet)
                            print(f"DECISION {state} {step}", flush=True)
                        if agent is None:
                            deadline = time.monotonic() + 1200
                            while not path.is_file():
                                if worker.poll() is not None or time.monotonic() >= deadline:
                                    raise RuntimeError(f"Worker stopped or choice timed out at step {step}")
                                time.sleep(0.25)
                            choice = visual.read_json(path)
                        elif path.is_file():
                            choice = visual.read_json(path)
                            if choice.get("source") not in {"vision_model", "only_valid_choice"}:
                                raise RuntimeError(f"Saved choice is missing agent provenance: {path}")
                        else:
                            past = issued.get(state, {})
                            recent = [{"step": old_step, "choice": past[old_step]["choice"],
                                       "reason": past[old_step]["reason"]}
                                      for old_step in list(past)[-HISTORY_LENGTH:]]
                            try:
                                choice = agent.decide(packet, picture, recent)
                            except RuntimeError as error:
                                raise RuntimeError(f"State {state}, step {step}: {error}") from error
                            visual.protocol.write_json(path, choice)
                        if choice["choice"] not in packet["valid_choices"]:
                            raise RuntimeError(f"Invalid recorded decision: state {state}, step {step}")
                        worker.stdin.write(json.dumps({"choice": choice["choice"], "reason": choice["reason"],
                                                       "step": step}, allow_nan=False) + "\n")
                        worker.stdin.flush()
                        if agent is not None:
                            issued.setdefault(state, {})[step] = choice
                    elif line.startswith(FINISHED_PREFIX):
                        result = json.loads(line[len(FINISHED_PREFIX):])
                        state = result["state"]
                        if state in ended or (expected_states is not None and state not in expected_states):
                            raise RuntimeError(f"Unexpected completed state {state}")
                        directory = output if expected_states is None else output / f"state-{state:02d}"
                        if agent is not None:
                            choices = issued.pop(state, {})
                            if [segment["step"] for segment in result["decisions"]] != list(choices):
                                raise RuntimeError(f"Worker did not execute the issued decision steps for state {state}")
                            for segment in result["decisions"]:
                                choice = choices[segment["step"]]
                                if any(segment[field] != choice[field] for field in ("choice", "reason")):
                                    raise RuntimeError(f"Worker decision mismatch at state {state}, step {segment['step']}")
                                segment["agent"] = {key: value for key, value in choice.items()
                                                    if key not in {"choice", "reason"}}
                            result["supervisor"] = agent.configuration()
                        visual.protocol.write_json(directory / "result.json", result)
                        ended.add(state)
                        print(f"FINISHED {state} {result['success']} {result['control_steps']}", flush=True)
                    else:
                        log.write(line)
                        log.flush()
                if worker.wait() or not ended or (expected_states is not None and ended != set(expected_states)):
                    raise RuntimeError(f"Simulation worker exited before completion. See {log_path}")
            finally:
                if worker.poll() is None:
                    worker.terminate()


def prepare_agent_run(output, agent, task):
    manifest = output / "weight-agent.json"
    if agent is None:
        if manifest.is_file():
            raise ValueError("This output directory belongs to an agent run; pass the original agent options")
        return
    configuration = {**agent.configuration(), "task": task, "decision_steps": DECISION_STEPS}
    if manifest.is_file():
        if visual.read_json(manifest) != configuration:
            raise ValueError("Agent configuration changed; use a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("Use a new output directory for visual agent results")
        visual.protocol.write_json(manifest, configuration)


def relay(args):
    args.output.mkdir(parents=True, exist_ok=False)
    prepare_agent_run(args.output, args.agent, None)
    relay_worker(args.output, args.host, args.remote_command, agent=args.agent)


def relay_batch(args):
    args.output.mkdir(parents=True, exist_ok=True)
    prepare_agent_run(args.output, args.agent, args.task)
    expected = list(range(args.start, args.stop))
    base = shlex.quote(args.remote_base)
    source = shlex.quote(args.remote_source)
    with ThreadPoolExecutor(max_workers=len(args.gpu)) as pool:
        futures = []
        for slot, gpu in enumerate(args.gpu):
            states = tuple(state for state in expected[slot::len(args.gpu)]
                           if not (args.output / f"state-{state:02d}" / "result.json").is_file())
            if not states:
                continue
            command = (
                f"set -e; base={base}; source={source}; tmp=$source/tmp-{gpu}; mkdir -p \"$tmp\"; "
                f"export CUDA_VISIBLE_DEVICES={gpu} MUJOCO_EGL_DEVICE_ID={gpu} CUDA_DEVICE_ORDER=PCI_BUS_ID "
                "PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "
                "TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "
                "JAX_COMPILATION_CACHE_DIR=\"$base/jax-cache\" TMPDIR=\"$tmp\" MPLCONFIGDIR=\"$tmp\" "
                "PYTHONPATH=\"$base/original-first-dynamic-120.jUg2l8:$base/physical-three.jk8jiz\"; "
                'exec "$base/.venv311/bin/python" -u "$source/run_ricl_visual_supervision.py" run '
                '--base "$base" --baseline "$base/libero-all.QI4SPB" '
                f'{args.task} {" ".join(map(str, states))}'
            )
            futures.append(pool.submit(relay_worker, args.output, args.host, command, states, gpu, args.agent))
        for future in futures:
            future.result()


def main():
    from ricl_weight_agent import add_agent_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    simulation = commands.add_parser("run")
    simulation.add_argument("--base", type=Path, required=True)
    simulation.add_argument("--baseline", type=Path, required=True)
    simulation.add_argument("task", choices=TARGETS)
    simulation.add_argument("states", type=int, nargs="+")
    local = commands.add_parser("relay")
    local.add_argument("--output", type=Path, required=True)
    add_agent_arguments(local)
    local.add_argument("host")
    local.add_argument("remote_command")
    batch = commands.add_parser("batch")
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--remote-base", required=True)
    batch.add_argument("--remote-source", required=True)
    batch.add_argument("--gpu", type=int, nargs="+", required=True)
    add_agent_arguments(batch)
    batch.add_argument("host")
    batch.add_argument("task", choices=TARGETS)
    batch.add_argument("start", type=int)
    batch.add_argument("stop", type=int)
    args = parser.parse_args()
    if args.mode == "batch" and (not 0 <= args.start < args.stop <= visual.STATES_PER_TASK or
                                 min(args.gpu) < 0 or len(set(args.gpu)) != len(args.gpu)):
        parser.error("Invalid state range or GPU list")
    if args.mode != "run":
        from ricl_weight_agent import WeightAgent

        if args.agent_base_url is not None and args.agent_model is None:
            parser.error("--agent-base-url requires --agent-model")
        try:
            args.agent = WeightAgent(args.agent_model, args.agent_base_url) if args.agent_model is not None else None
        except ValueError as error:
            parser.error(str(error))
    {"run": run, "relay": relay, "batch": relay_batch}[args.mode](args)


if __name__ == "__main__":
    main()
