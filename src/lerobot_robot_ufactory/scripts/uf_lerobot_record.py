import sys
import argparse
import logging
import json
import time
from pathlib import Path
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from pprint import pformat
import lerobot_robot_ufactory  # noqa: F401  (registers this package's plugins)
from lerobot.scripts.lerobot_record import (
    RecordConfig, RobotProcessorPipeline, LeRobotDataset, VideoEncodingManager,
    init_logging, make_robot_from_config, make_teleoperator_from_config, make_default_processors,
    combine_feature_dicts, aggregate_pipeline_dataset_features, create_initial_features,
    sanity_check_dataset_robot_compatibility, register_third_party_plugins
)
from lerobot.utils.visualization_utils import (
    init_visualization,
    shutdown_visualization,
)
from lerobot_robot_ufactory.configs import parser
from lerobot_robot_ufactory.scripts._uf_lerobot.record_loop import record_loop  # 覆盖星号导入的原生 record_loop
from lerobot_robot_ufactory.teleoperators.uf_mock_teleop import UFMockTeleop
from lerobot_robot_ufactory.teleoperators.space_mouse import SpaceMouseTeleop
from lerobot_robot_ufactory.teleoperators.base_teleop import UFBaseTeleop
from lerobot_robot_ufactory.utils.keyboard import KeyboardState, register_keyboard_controls
from lerobot_robot_ufactory.utils.stop_signals import stop_on_signals
from lerobot_robot_ufactory.utils.gello_setup import (
    check_and_confirm_start, close_devices, enable_arm, hold_arm, lock_devices, release_locks,
)


def record(
    cfg: RecordConfig,
    teleop_action_processor: RobotProcessorPipeline | None = None,
    robot_action_processor: RobotProcessorPipeline | None = None,
    robot_observation_processor: RobotProcessorPipeline | None = None,
    *,
    collection=None,
) -> LeRobotDataset | None:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if collection is not None:
        from lerobot_robot_ufactory.scripts._uf_lerobot.episode import (
            Episode, bind_arms, create_session, remove_if_empty,
        )
        from lerobot_robot_ufactory.scripts._uf_lerobot.episode_rgb import CameraRig
        from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import check_matches_profile

        setup = collection["setup"]
        check_matches_profile(setup, cfg.robot)  # Before any device is constructed.
        robot_config = without_cameras(cfg.robot)  # The episode format reads cameras natively.
    else:
        robot_config = cfg.robot

    if cfg.display_data:
        init_visualization(
            cfg.display_mode, session_name="recording", ip=cfg.display_ip, port=cfg.display_port
        )
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(robot_config)
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    if collection is not None:
        arms = bind_arms(robot, teleop, setup, collection["robot_camera"])

    # Fall back to identity pipelines when the caller doesn't supply processors.
    if (
        teleop_action_processor is None
        or robot_action_processor is None
        or robot_observation_processor is None
    ):
        _t, _r, _o = make_default_processors()
        teleop_action_processor = teleop_action_processor or _t
        robot_action_processor = robot_action_processor or _r
        robot_observation_processor = robot_observation_processor or _o

    if collection is None:
        dataset_features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(
                    action=robot.action_features
                ),  # TODO(steven, pepijn): in future this should be come from teleop or policy
                use_videos=cfg.dataset.video,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=cfg.dataset.video,
            ),
        )

    dataset = None
    listener = None
    resources = ExitStack()
    devices_closed = False
    shutdown_errors = []
    stop_failed = False

    def close_once():
        nonlocal devices_closed
        if not devices_closed:
            shutdown_errors.extend(close_devices(robot, teleop))
            devices_closed = True

    device_locks = []
    session_dir = None
    recorded_episodes = 0
    try:
        # Before anything is opened or created: the GELLO driver kills other port users.
        device_locks = lock_devices(cfg)
        if collection is not None:
            session_dir, session = create_session(Path(collection["root"]), setup["setup_id"])
            cameras = resources.enter_context(CameraRig(collection["cameras"], collection["board_status"]))
            robot.capture_episode_signals = True
        elif cfg.resume:
            num_cameras = len(robot.cameras) if hasattr(robot, 'cameras') else 0
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes if num_cameras > 0 else 0,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras
                if num_cameras > 0
                else 0,
            )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            # Reject eval_ prefix — for policy evaluation use lerobot-rollout
            repo_name = cfg.dataset.repo_id.split('/', 1)[-1]
            if repo_name.startswith('eval_'):
                raise ValueError(
                    "Dataset names starting with 'eval_' are reserved for policy evaluation. "
                    "lerobot-record is for data collection only. Use lerobot-rollout for policy deployment."
                )
            cfg.dataset.stamp_repo_id()
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type=robot.name,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )

        # Connect the teleoperator before the robot so the robot isn't left idle (and possibly
        # tripping a firmware watchdog) during teleop init. Matches lerobot_record.py.
        if teleop is not None:
            teleop.connect()
        robot.connect()

        if collection is None and not cfg.dataset.streaming_encoding:
            logging.info(
                "Streaming encoding is disabled. If you have capable hardware, consider enabling it for way faster episode saving. --dataset.streaming_encoding=true --dataset.encoder_threads=2 # --dataset.rgb_encoder.vcodec=auto. More info in the documentation: https://huggingface.co/docs/lerobot/streaming_video_encoding"
            )

        is_uf_teleop = isinstance(teleop, UFBaseTeleop)

        _events = {
            'exit': False,
            'exit_early': False,
            'rerecord_episode': False,
            'recorded': False,
        }
        _key_dict = {
            'key.esc': False,   # exit
            'key.enter': False, # help
            'key.space': False, # record
            'key.left': False,  # rerecord
            'key.right': False, # save
        }
        kb_state = KeyboardState(key_dict=_key_dict, events=_events)

        recording_help = ('⌨   [ESC] Exit  [←] Stop (default discard)  [→] Stop'
                          if collection is not None else '⌨   [ESC] Exit  [←] Discard(Rerecord)  [→] Save')

        def on_key_press(key):
            if key == 'key.enter':
                if kb_state.get_event('recorded'):
                    print(recording_help)
                else:
                    print('⌨   [ESC] Exit  [Space] Start Record')
            elif key == 'key.esc':
                kb_state.set_event('exit_early', True)
            elif key in ('key.left', 'key.right') and kb_state.get_event('recorded'):
                if key == 'key.left':
                    kb_state.set_event('rerecord_episode', True)
                kb_state.set_event('exit_early', True)
            elif key == 'key.space' and not kb_state.get_event('recorded'):
                kb_state.set_event('rerecord_episode', False)
                kb_state.set_event('exit_early', False)
                kb_state.set_event('recorded', True)

        def stop_requested():
            if kb_state.get_event("exit") or kb_state.get_event("exit_early"):
                return True
            return collection is not None and cameras.failed()

        listener, kb_state = register_keyboard_controls(
            kb_state=kb_state,
            on_press=on_key_press,
            help_text='Episode Record Loop',
        )
        if not listener:
            input('⌨   Press Enter to start record >>> ')
            if is_uf_teleop:
                teleop.set_teleop_enabled(True, robot.get_observation())
            kb_state.set_event('recorded', True)
            print('\n********** Episode Record Loop Start **********')

        with (VideoEncodingManager(dataset) if dataset is not None else nullcontext()), \
                ExitStack() as before_finalize:
            # Leaving this block finalizes a LeRobot dataset, which can take a while.
            # Stop the devices first, whether the loop ended normally or not.
            before_finalize.callback(close_once)
            recorded_episodes = 0
            while not kb_state.get_event('exit') and recorded_episodes < cfg.dataset.num_episodes:
                time.sleep(0.01)
                if kb_state.get_event('exit'):
                    break
                if collection is not None:
                    cameras.check()

                if teleop is not None and isinstance(teleop, UFMockTeleop):
                    if kb_state.get_event('exit'):
                        continue
                    teleop.configure(events=kb_state.events)
                    if kb_state.get_event('rerecord_episode'):
                        kb_state.set_event('rerecord_episode', False)
                        kb_state.set_event('exit_early', False)
                        input('\n⌨   Press Enter to regenerate random target location >>>>> ')
                        continue
                    if kb_state.get_event('exit'):
                        continue
                    kb_state.set_event('recorded', True)

                if kb_state.get_event('recorded'):
                    if is_uf_teleop and not kb_state.get_event('exit_early'):
                        if not isinstance(teleop, SpaceMouseTeleop):
                            if collection is not None:
                                robot.configure(stop_requested=stop_requested)
                            else:
                                robot.configure()
                        elif not stop_requested():
                            enable_arm(robot)  # The previous trial ended with hold().
                        if kb_state.get_event('exit'):
                            break
                        if not stop_requested():
                            obs = robot.get_observation()
                            if not stop_requested():
                                teleop.set_teleop_enabled(True, obs)
                    if collection is not None:
                        number = recorded_episodes
                    else:
                        number = dataset.num_episodes
                    print(f'Recording episode {number}')
                    if listener:
                        print(recording_help)
                    loop_args = dict(
                        robot=robot, events=kb_state.events, fps=cfg.dataset.fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        teleop=teleop, control_time_s=cfg.dataset.episode_time_s,
                        display_data=cfg.display_data, display_mode=cfg.display_mode,
                        display_compressed_images=display_compressed_images,
                    )
                    if collection is None:
                        record_loop(**loop_args, dataset=dataset, single_task=cfg.dataset.single_task)
                        try:
                            hold_arm(robot)
                        except OSError as exc:
                            # Save or discard the trial as the operator chose, then report this.
                            stop_failed = True
                            shutdown_errors.append(exc)
                            close_once()
                    else:
                        acquisition_error = None
                        with Episode(session_dir, session, number, arms, cfg.dataset.fps) as episode:
                            with cameras.capture(episode) as videos:
                                keep_devices_connected = False
                                try:
                                    try:
                                        record_loop(**loop_args, episode_recording=(episode, cameras, videos))
                                        cameras.check()
                                        cameras.check_writers(videos)
                                    except OSError as exc:
                                        acquisition_error = exc
                                    finally:
                                        teleop.set_teleop_enabled(False)
                                    keep_devices_connected = acquisition_error is None and not kb_state.get_event("exit")
                                    if keep_devices_connected:
                                        try:
                                            hold_arm(robot)
                                        except OSError as exc:
                                            # The trial's data is complete. Disconnect (which retries the
                                            # stop), let the operator review it, then report the failure.
                                            shutdown_errors.append(exc)
                                            keep_devices_connected = False
                                finally:
                                    if not keep_devices_connected:
                                        close_once()
                            if acquisition_error is None:
                                try:
                                    cameras.check_writers(videos)
                                except OSError as exc:
                                    acquisition_error = exc
                            if acquisition_error is not None:
                                close_once()
                                episode.acquisition_error = {"type": type(acquisition_error).__name__,
                                                             "message": str(acquisition_error)}
                                logging.error("Acquisition stopped: %s", acquisition_error)
                            if listener is not None:
                                listener.stop()
                                listener = None
                            if episode.steps:
                                camera_results = cameras.results(videos, episode.duration_ns)
                                frameless = [camera_id for camera_id, result in camera_results.items()
                                             if not result["timestamps"]]
                                if frameless:
                                    print(f"No video frames from {', '.join(frameless)}: "
                                          "this trial can only be kept as fail.")
                                outcome, keep = review_episode(
                                    default_discard=kb_state.get_event("rerecord_episode"),
                                    command_failed=bool(episode.command_failures),
                                    only_fail=acquisition_error is not None or bool(frameless),
                                )
                                if keep:
                                    episode.finalize(outcome, camera_results, episode.duration_ns)
                                    recorded_episodes += 1
                                    print(f"[Episode {number}] saved", flush=True)
                            else:
                                print("Episode stopped before the first control step. Nothing was saved.")
                        if acquisition_error is not None:
                            raise acquisition_error
                        if kb_state.get_event("exit") or devices_closed:
                            break  # Esc, or the arm did not confirm its stop (raised below).
                        if recorded_episodes < cfg.dataset.num_episodes:
                            kb_state.set_event("recorded", False)
                            kb_state.set_event("rerecord_episode", False)
                            kb_state.set_event("exit_early", False)
                            listener, kb_state = register_keyboard_controls(
                                kb_state=kb_state, on_press=on_key_press, help_text="Episode Record Loop"
                            )
                            if listener is not None:
                                print("⌨   [ESC] Exit  [Space] Start Record")
                            else:
                                input("⌨   Press Enter to start the next episode >>> ")
                                kb_state.set_event("recorded", True)
                        continue
                else:
                    continue
                if kb_state.get_event('exit'):
                    break
                if kb_state.get_event('rerecord_episode'):
                    print('Re-record episode')
                    kb_state.set_event('rerecord_episode', False)
                    kb_state.set_event('exit_early', False)
                    if is_uf_teleop:
                        teleop.set_teleop_enabled(False)
                    dataset.clear_episode_buffer()
                    if devices_closed:
                        break  # The arm did not confirm its stop; the error is raised below.
                    kb_state.set_event('recorded', False)
                    if listener:
                        print('⌨   [ESC] Exit  [Space] Start Re-record')
                    else:
                        input('\n⌨   Press Enter to rerecord this episode >>>>> ')
                        kb_state.set_event('recorded', True)
                    continue

                if kb_state.get_event('recorded') and not kb_state.get_event('exit'):
                    if is_uf_teleop:
                        teleop.set_teleop_enabled(False)
                    if dataset.has_pending_frames():
                        print(f'[Episode {dataset.num_episodes}] saving ...')
                        dataset.save_episode()
                        print(f'[Episode {dataset.num_episodes}] save finish')
                        recorded_episodes += 1
                    else:
                        print('Episode stopped before the first control step. Nothing was saved.')
                    if devices_closed:
                        break  # The arm did not confirm its stop; the error is raised below.
                    kb_state.set_event('exit_early', False)
                    kb_state.set_event('recorded', False)
                    if listener:
                        print('⌨   [ESC] Exit  [Space] Start Record')
                    else:
                        input('⌨   Press Enter to record at the next episode >>>>> ')
                        kb_state.set_event('recorded', True)
    finally:
        print('\n********** Episode Record Loop Exit **********')

        try:
            close_once()
        finally:
            try:
                if listener is not None:
                    listener.stop()
            finally:
                try:
                    resources.close()
                finally:
                    release_locks(device_locks)
                    if session_dir is not None and recorded_episodes == 0:
                        try:
                            if remove_if_empty(session_dir):
                                print("No trial was kept; the empty session folder was removed.")
                        except OSError:
                            logging.warning("Could not remove the empty session folder %s", session_dir)

        if dataset:
            dataset.finalize()

        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)

        if collection is None and cfg.dataset.push_to_hub:
            if dataset and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning('No episodes saved — skipping push to hub')
        if shutdown_errors and (collection is not None or stop_failed):
            raise ConnectionError(f"Device shutdown failed: {shutdown_errors[0]}") from shutdown_errors[0]
    if collection is not None and recorded_episodes:
        print(f"Saved {recorded_episodes} trial(s) in {session_dir / 'episodes'}")
    return dataset


def without_cameras(robot_config):
    """The same arms, with no LeRobot cameras (on a two-arm profile, cameras sit on one arm)."""
    if getattr(robot_config, "robots", None):
        return replace(robot_config, robots={key: replace(child, cameras={})
                                             for key, child in robot_config.robots.items()})
    return replace(robot_config, cameras={})

def discard_typed_keys():
    """Keys pressed during the trial (Space, arrows) also reached the terminal; drop them."""
    try:
        import termios
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass  # Not a terminal: nothing was buffered.


def review_episode(*, default_discard, command_failed, only_fail):
    discard_typed_keys()
    allowed = ("fail",) if only_fail else ("success", "fail")
    default = "fail" if (command_failed or only_fail) else ""
    while True:
        answer = input(f"Episode outcome ({'/'.join(allowed)}){' [fail]' if default else ''}: ").strip().lower()
        outcome = {"s": "success", "f": "fail"}.get(answer, answer) or default
        if outcome in allowed:
            break
    while True:
        answer = input(f"Keep the episode? [{'y/N' if default_discard else 'Y/n'}]: ").strip().lower()
        if not answer:
            return outcome, not default_discard
        if answer in ("yes", "no", "y", "n"):
            return outcome, answer in ("yes", "y")


@parser.wrap()
def get_cfg(cfg: RecordConfig) -> RecordConfig:
    return cfg

def main():
    try:
        with stop_on_signals():
            return _run_record_command()
    except KeyboardInterrupt:
        return 130


def _run_record_command():
    arg_parser = argparse.ArgumentParser(description='configuration args')
    arg_parser.add_argument('--check-config', action='store_true',
                            help='Parse/check mappings without opening any hardware')
    arg_parser.add_argument('-r',
                       action='store_true', # specify --resume if resume needs to be True
                       default=False,
                       help='Whether contitue recording on existing dataset (default: False)')
    arg_parser.add_argument('-s', '--streaming-encoding',
                       action='store_true',
                       default=False,
                       help='Streaming encoding or not')
    arg_parser.add_argument("--collection-context", type=Path, help=argparse.SUPPRESS)
    args, unknown = arg_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + unknown
    register_third_party_plugins()
    cfg = get_cfg()
    if (code := check_and_confirm_start(cfg, check_only=True)) is not None:
        return code
    if cfg.dataset.root is not None:
        cfg.dataset.root = Path(cfg.dataset.root).expanduser()
    if args.check_config:
        print('Configuration structure OK. Hardware availability, pairing and recording are not tested.')
        return
    if args.r:
        cfg.resume = True
    cfg.play_sounds = False
    if args.streaming_encoding and not cfg.dataset.streaming_encoding:
        cfg.dataset.streaming_encoding = True
    if (code := check_and_confirm_start(cfg)) is not None:
        return code
    collection = (json.loads(args.collection_context.read_text(encoding="utf-8"))
                  if args.collection_context else None)
    try:
        record(cfg, collection=collection) if collection is not None else record(cfg)
    except (EOFError, KeyboardInterrupt):
        if collection is None:
            raise
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        if collection is None:
            raise
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
