# SPDX-License-Identifier: Apache-2.0
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import soundfile as sf
import torch

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan_Animate_2_14B_Config
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import (
    get_model_info,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
    ComponentOffloadStrategy,
)
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.dense_backbone import (
    ViduS3DenseBackbone,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import renoise_avatar_head
from sglang.multimodal_gen.runtime.models.vaes.vidu_s3_audio.dac import ResidualUnit
from sglang.multimodal_gen.runtime.pipelines.vidu_s3 import ViduS3Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
    conditioning,
    denoising,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.timeline import (
    parse_avatar_reference_timeline,
)


def test_avatar_default_encoders_run_on_driver_and_offload():
    """The CPU-loaded text and audio models must run on the driver GPU."""
    stages = []
    pipeline = SimpleNamespace(
        snapshot=SimpleNamespace(task="avatar"),
        modules={
            name: torch.nn.Identity()
            for name in ViduS3Pipeline._required_config_modules
        },
        component_residency_strategies={},
        add_stage=stages.append,
    )
    server_args = SimpleNamespace(
        encoder_parallel=None,
        num_gpus=4,
        explicit_residency_mode=lambda name: None,
        should_configure_layerwise_offload_for_lazy_component=lambda name: False,
    )
    ViduS3Pipeline.create_pipeline_stages(pipeline, server_args)
    for stage in stages[:2]:
        assert (
            stage.parallelism_type
            == StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS
        )
    for name in ("text_encoder", "audio_vae", "audio_encoder"):
        assert isinstance(
            pipeline.component_residency_strategies[name], ComponentOffloadStrategy
        )


def test_avatar_audio_uses_each_encoder_while_it_is_resident(tmp_path):
    """Starting Wav2Vec2 residency before DAC runs sends DAC back to the CPU."""
    path = tmp_path / "speech.wav"
    sf.write(path, torch.zeros(48000).numpy(), 48000)
    active = None

    @contextmanager
    def use(*, component_name, module):
        nonlocal active
        active = component_name
        yield module
        active = None

    def encode_dac(wave):
        assert active == "audio_vae"
        return wave.new_zeros(1, 64, wave.size(-1) // 960)

    def encode_speech(wave):
        assert active == "audio_encoder"
        return wave.new_zeros(1, wave.size(-1) // 960, 768)

    dac = SimpleNamespace(sample_rate=48000, downsampling_ratio=960, encode=encode_dac)
    stage = conditioning.ViduS3AudioEncodingStage(
        {"audio_vae": dac, "audio_encoder": encode_speech}
    )
    stage.use_declared_component = use
    batch = SimpleNamespace(num_frames=25, audio_path=path, extra={})
    stage.forward(batch, None)
    assert batch.extra["audio_ref"].shape == (1, 64, 58)
    assert batch.extra["speech_cond"].shape == (1, 768, 58)


def test_dac_normalized_weight_follows_component_offload():
    """Legacy DAC convolutions kept their last computed weight on the old device."""
    conv = ResidualUnit(2).block[3]
    weight = torch.tensor([[[3.0], [4.0]], [[4.0], [3.0]]])
    bias = torch.zeros(2)
    conv.load_state_dict(
        {"weight_g": torch.full((2, 1, 1), 5.0), "weight_v": weight, "bias": bias}
    )
    wave = torch.ones(1, 2, 8)
    torch.testing.assert_close(conv(wave), torch.nn.functional.conv1d(wave, weight))
    conv.to("meta")
    assert conv.weight.device.type == "meta"


def test_native_root_without_diffusers_metadata(tmp_path):
    (tmp_path / "refiner").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    info = get_model_info(str(tmp_path))
    assert info.pipeline_cls.pipeline_name == "ViduS3Pipeline"
    assert info.sampling_param_cls is ViduS3SamplingParams
    assert info.pipeline_config_cls is ViduS3PipelineConfig


@pytest.mark.parametrize(
    ("variant", "mode", "resolutions"),
    [
        ("editing-mini", "server", None),
        ("avatar-mini", "server", None),
        ("editing-mini", "request", ["128x128"]),
    ],
)
def test_synthetic_warmup_rejected_before_building_request(variant, mode, resolutions):
    """Synthetic startup requests lack the task media and caption segments."""
    args = SimpleNamespace(
        model_variant=variant,
        warmup_mode=mode,
        warmup_resolutions=resolutions,
        nnodes=1,
        dp_size=1,
        pp_size=1,
        enable_cfg_parallel=False,
        ring_degree=1,
        encoder_parallel=None,
        num_gpus=1,
    )
    config = ViduS3PipelineConfig()
    with pytest.raises(ValueError, match="--warmup-mode off"):
        config.validate_server_args(args)
    args.warmup_mode = "off"
    args.warmup_resolutions = None
    config.validate_server_args(args)


def test_vidu_repo_requires_the_publisher_id():
    assert is_registered_diffusion_model_path("GensPI/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/my-vidu-s3-adapter")


@pytest.mark.parametrize("directory", ["vidu-s3", "ViduS3Pipeline"])
def test_wan_snapshot_with_vidu_directory_name_selects_wan(
    tmp_path, monkeypatch, directory
):
    snapshot = tmp_path / directory
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "vae").mkdir()
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {"_class_name": "WanAnimate2Pipeline", "_diffusers_version": "0.40.0"}
        )
    )
    monkeypatch.chdir(tmp_path)
    info = get_model_info(directory)
    assert info.pipeline_cls.pipeline_name == "WanAnimate2Pipeline"
    assert info.pipeline_config_cls is Wan_Animate_2_14B_Config


@pytest.mark.parametrize("refs", [[], ["one", "two", "three"]])
def test_editing_requires_one_or_two_references(refs):
    params = ViduS3SamplingParams(video_path="source.mp4", reference_images=refs)
    with pytest.raises(ValueError, match="one or two"):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


def test_avatar_half_second_grid():
    config = ViduS3PipelineConfig(task_type=ModelTaskType.S2V)
    params = ViduS3SamplingParams(
        image_path="portrait.png", audio_path="speech.wav", num_frames=48
    )
    with pytest.raises(ValueError, match="frames"):
        params._validate_with_pipeline_config(config)
    params.num_frames = 49
    params._validate_with_pipeline_config(config)


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        ({"width": 640, "height": 900}, "multiples of 32"),
        ({"video_path": ["first.mp4", "second.mp4"]}, "one source video"),
        ({"save_output": True, "output_file_name": "output.png"}, "MP4"),
    ],
)
def test_rejects_invalid_editing_inputs_before_scheduling(inputs, error):
    kwargs = {"video_path": "source.mp4", "reference_images": ["reference.png"]}
    params = ViduS3SamplingParams(**(kwargs | inputs))
    with pytest.raises(ValueError, match=error):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


def test_refiner_receives_previous_unmarked_frame(monkeypatch):
    monkeypatch.setattr(
        denoising, "get_replica_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages import (
        encode_while_decoding,
    )

    monkeypatch.setattr(
        encode_while_decoding, "streamed_video_output_path", lambda *args: None
    )

    class Refiner:
        def reset(self):
            pass

        def infer(self, request):
            if request.latent_start == 0:
                assert request.reference_latent is None
            else:
                torch.testing.assert_close(
                    request.reference_latent, torch.full((1, 3, 1, 128, 128), -0.5)
                )
            return request.video_latent

    class Codec:
        decoder = SimpleNamespace(reset_causal_decode_state=lambda: None)

        def decode_chunk(self, z):
            return z

        def encode(self, x, *, image):
            return x.clone()

    refiner = Refiner()
    stage = denoising.ViduS3RefineDecodeStage(refiner, Codec(), False)
    req = SimpleNamespace(
        seed=5,
        quality="exact",
        metrics=None,
        extra={
            "valid_frames": 3,
            "windows": [
                torch.full((1, 3, 1, 128, 128), -0.5),
                torch.full((1, 3, 4, 128, 128), 1.0),
            ],
        },
    )
    monkeypatch.setattr(stage, "check_cancelled", lambda batch: None)
    output = stage.forward(req, None)
    assert output.output.shape == (1, 3, 3, 128, 128)
    assert output.output[0, 0, 0, 0, 0] == 0.25
    assert output.output[0, 0, 2, 0, 0] == 1


def test_cancel_between_editing_steps():
    evaluated = []

    def editing_step(video, source, step, pos, cache, **kwargs):
        evaluated.append(step)
        return torch.zeros_like(video), ()

    def cancel():
        raise RequestCancelledError(["editing"])

    model = SimpleNamespace(
        timesteps=(0.0, 0.75, 1.0), dtype=torch.float32, editing_step=editing_step
    )
    with pytest.raises(RequestCancelledError):
        ViduS3DenseBackbone.editing_denoise(
            model, torch.zeros(1), None, None, (), cache_sink=False, on_step=cancel
        )
    assert evaluated == [2]


@pytest.mark.parametrize(
    "entries",
    [
        [{"start": -1, "images": []}],
        [{"start": 0.5, "images": []}, {"start": 0.5, "images": []}],
        [{"start": float("nan"), "images": []}],
        [{"start": 0, "images": ["a", "b", "c", "d"]}],
        [{"start": 0, "images": "a.png"}],
    ],
)
def test_invalid_avatar_reference_timeline(entries):
    with pytest.raises(ValueError, match="Avatar reference"):
        parse_avatar_reference_timeline(entries, 2.0)


def test_avatar_changes_reference_set_on_body_boundaries(monkeypatch):
    class Backbone:
        def __init__(self):
            self.active = []

        def reset(self):
            pass

        def infer(self, request, *, on_step):
            self.active.append(request.references)
            return torch.zeros(1, 1, 1, 1, 1)

    refs = {key: torch.tensor(i) for i, key in enumerate(("fan", "bag"))}
    changes = [
        (0, ("bag",)),
        (0.1, ("fan",)),
        (0.2, ("bag", "fan")),
        (1.5, ()),
    ]
    model = Backbone()
    stage = denoising.ViduS3BackboneStage(model, True)
    monkeypatch.setattr(stage, "check_cancelled", lambda batch: None)
    batch = SimpleNamespace(
        seed=42,
        height=64,
        width=64,
        quality="exact",
        latents=None,
        prompt_embeds=[None],
        prompt_attention_mask=[None],
        extra={
            "valid_frames": 49,
            "avatar_reference_changes": changes,
            "avatar_reference_latents": refs,
            "caption_intervals": [(0, 2)],
            "audio_ref": None,
            "speech_cond": None,
        },
    )
    stage.forward(batch, None)
    assert model.active == [
        (refs["bag"],),
        (refs["bag"],),
        (refs["bag"], refs["fan"]),
        (refs["bag"], refs["fan"]),
        (),
    ]
    assert model.active[0] is model.active[1]
    assert model.active[2] is model.active[3]


def test_avatar_renoise_uses_a_separate_token_ordered_rng():
    tokens = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    seed = 123
    state = torch.get_rng_state()
    expected_noise = torch.randn(
        tokens.shape, generator=torch.Generator().manual_seed(seed + 1)
    )
    torch.testing.assert_close(
        renoise_avatar_head(tokens, 0.1, seed), 0.9 * tokens + 0.1 * expected_noise
    )
    assert torch.equal(state, torch.get_rng_state())
