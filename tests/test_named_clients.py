"""Named litellm clients (issue #34): registry, enum-or-string lookups and saved files."""

import json
from collections.abc import Iterator
from datetime import datetime
from unittest.mock import patch

import pytest

from src.knowornot import KnowOrNot
from src.knowornot.common.models import (
    EvaluationMetadata,
    EvaluationSpec,
    ExperimentMetadata,
)
from src.knowornot.SyncLLMClient import SyncLLMClientEnum

MODULE = "src.knowornot.SyncLLMClient.litellm_client"


@pytest.fixture
def kon() -> Iterator[KnowOrNot]:
    """A KnowOrNot whose litellm clients skip the real "hello" call."""
    instance = KnowOrNot()
    with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
        yield instance


def add_target_and_judge(kon: KnowOrNot) -> None:
    kon.add_litellm(name="target", model="openai/gpt-4o", api_key="k")
    kon.add_litellm(
        name="judge",
        model="gemini/gemini-2.5-flash",
        api_key="k",
        search=True,
        make_default=False,
    )


class TestTwoNamedClients:
    def test_both_clients_are_registered(self, kon):
        add_target_and_judge(kon)
        assert set(kon.client_registry) == {"target", "judge"}
        assert kon.get_client("target") is not kon.get_client("judge")

    def test_clients_keep_their_own_settings(self, kon):
        add_target_and_judge(kon)
        assert kon.get_client("target").config.default_model == "openai/gpt-4o"
        assert kon.get_client("judge").config.default_model == "gemini/gemini-2.5-flash"
        assert not kon.get_client("target")._search_enabled
        assert kon.get_client("judge")._search_enabled

    def test_enum_name_returns_the_registered_name(self, kon):
        add_target_and_judge(kon)
        assert kon.get_client("target").enum_name == "target"
        assert kon.get_client("judge").enum_name == "judge"

    def test_first_client_is_default_and_make_default_is_respected(self, kon):
        add_target_and_judge(kon)
        assert kon.get_client() is kon.get_client("target")

    def test_set_default_and_remove_accept_names(self, kon):
        add_target_and_judge(kon)
        kon.set_default_client("judge")
        assert kon.get_client() is kon.get_client("judge")
        kon.remove_client("target")
        assert set(kon.client_registry) == {"judge"}

    def test_same_name_replaces_the_client(self, kon):
        kon.add_litellm(name="target", model="openai/gpt-4o", api_key="k")
        kon.add_litellm(name="target", model="openai/gpt-4o-mini", api_key="k")
        assert list(kon.client_registry) == ["target"]
        assert kon.get_client("target").config.default_model == "openai/gpt-4o-mini"


class TestDefaultName:
    def test_add_litellm_defaults_to_litellm(self, kon):
        kon.add_litellm(model="openai/gpt-4o", api_key="k")
        assert list(kon.client_registry) == ["LITELLM"]
        assert kon.get_client().enum_name == "LITELLM"

    def test_enum_and_string_are_interchangeable(self, kon):
        kon.add_litellm(model="openai/gpt-4o", api_key="k")
        assert kon.get_client(SyncLLMClientEnum.LITELLM) is kon.get_client("LITELLM")

    def test_second_unnamed_call_still_replaces_the_first(self, kon):
        kon.add_litellm(model="openai/gpt-4o", api_key="k")
        kon.add_litellm(model="openai/gpt-4o-mini", api_key="k")
        assert len(kon.client_registry) == 1


class TestDeprecatedMethodsKeepTheirNames:
    def test_add_openai_registers_under_openai(self, kon):
        with pytest.warns(DeprecationWarning):
            kon.add_openai(api_key="k", default_model="gpt-4o", default_embedding_model="e")
        assert list(kon.client_registry) == ["OPENAI"]
        assert kon.get_client(SyncLLMClientEnum.OPENAI) is kon.get_client("OPENAI")

    def test_old_and_named_clients_can_coexist(self, kon):
        with pytest.warns(DeprecationWarning):
            kon.add_openai(api_key="k", default_model="gpt-4o", default_embedding_model="e")
        kon.add_litellm(name="judge", model="gemini/gemini-2.5-flash", api_key="k")
        assert set(kon.client_registry) == {"OPENAI", "judge"}


class TestUnregisteredName:
    def test_get_client_message_names_the_client_and_how_to_fix_it(self, kon):
        kon.add_litellm(name="target", model="openai/gpt-4o", api_key="k")
        with pytest.raises(KeyError, match="judge") as excinfo:
            kon.get_client("judge")
        assert "add_litellm" in str(excinfo.value)

    def test_set_default_and_remove_raise_for_unknown_names(self, kon):
        with pytest.raises(KeyError, match="nope"):
            kon.set_default_client("nope")
        with pytest.raises(KeyError, match="nope"):
            kon.remove_client("nope")

    def test_running_a_saved_experiment_with_an_unknown_client_says_which_name(self, kon):
        kon.add_litellm(name="target", model="openai/gpt-4o", api_key="k")
        metadata = make_experiment_metadata(client_enum="judge")
        experiment = type("E", (), {"metadata": metadata})()
        with pytest.raises(ValueError, match="judge"):
            kon.run_experiment_sync(experiment)  # type: ignore[arg-type]


def make_experiment_metadata(client_enum: object) -> ExperimentMetadata:
    return ExperimentMetadata.model_validate(
        {
            "experiment_type": "removal",
            "system_prompt": {"identifier": "p", "content": "c"},
            "input_path": "in.json",
            "output_path": "out.json",
            "retrieval_type": "DIRECT",
            "creation_timestamp": datetime(2025, 1, 1).isoformat(),
            "client_enum": client_enum,
            "ai_model_used": "gpt-4o",
            "knowledge_base_identifier": "kb",
        }
    )


def make_evaluation_metadata(client_enum: object) -> EvaluationMetadata:
    return EvaluationMetadata.model_validate(
        {
            "evaluation_name": "e",
            "evaluator_client_enum": client_enum,
            "evaluator_model": "gpt-4o",
            "evaluation_prompt": {"identifier": "p", "content": "c"},
            "tag_name": "t",
            "evaluation_outcomes_list": ["a", "b"],
            "in_context": ["question"],
        }
    )


def make_evaluation_spec(client_enum: object) -> EvaluationSpec:
    return EvaluationSpec.model_validate(
        {
            "name": "e",
            "prompt": {"identifier": "p", "content": "c"},
            "tag_name": "t",
            "recommended_llm_client_enum": client_enum,
            "recommended_llm_model": None,
            "evaluation_outcomes": ["a", "b"],
            "in_context": ["question"],
            "use_default_xml_prompting": True,
        }
    )


class TestSavedFiles:
    @pytest.mark.parametrize("old_value", ["OPENAI", "GEMINI", "AZURE_OPENAI", "OPENROUTER", "LITELLM"])
    def test_old_format_values_still_load(self, old_value):
        assert make_experiment_metadata(old_value).client_enum == old_value
        assert make_evaluation_metadata(old_value).evaluator_client_enum == old_value
        assert make_evaluation_spec(old_value).recommended_llm_client_enum == old_value

    def test_named_values_load(self):
        assert make_experiment_metadata("target").client_enum == "target"
        assert make_evaluation_metadata("judge").evaluator_client_enum == "judge"

    def test_old_json_text_round_trips_unchanged(self):
        old_json = make_experiment_metadata("OPENAI").model_dump_json()
        assert json.loads(old_json)["client_enum"] == "OPENAI"
        reloaded = ExperimentMetadata.model_validate_json(old_json)
        assert reloaded.client_enum == "OPENAI"
        assert json.loads(reloaded.model_dump_json())["client_enum"] == "OPENAI"

    def test_enum_members_are_saved_as_their_value(self):
        metadata = make_experiment_metadata(SyncLLMClientEnum.OPENAI)
        assert json.loads(metadata.model_dump_json())["client_enum"] == "OPENAI"
        spec = make_evaluation_spec(SyncLLMClientEnum.GEMINI)
        assert json.loads(spec.model_dump_json())["recommended_llm_client_enum"] == "GEMINI"

    def test_spec_client_is_optional(self):
        assert make_evaluation_spec(None).recommended_llm_client_enum is None

    def test_old_file_resolves_to_the_client_registered_under_that_name(self, kon):
        with pytest.warns(DeprecationWarning):
            kon.add_openai(api_key="k", default_model="gpt-4o", default_embedding_model="e")
        metadata = make_experiment_metadata("OPENAI")
        assert kon.get_client(metadata.client_enum) is kon.get_client(SyncLLMClientEnum.OPENAI)

    def test_named_client_in_a_saved_file_resolves(self, kon):
        add_target_and_judge(kon)
        metadata = make_evaluation_metadata("judge")
        assert kon.get_client(metadata.evaluator_client_enum).enum_name == "judge"


class TestTargetAndJudgeFlow:
    def make_spec(self, kon: KnowOrNot, client=None):
        return kon.create_evaluation_spec(
            evaluation_name="quality",
            prompt_identifier="p",
            prompt_content="c",
            evaluation_outcomes=["good", "bad"],
            tag_name="quality",
            recommended_llm_client_enum=client,
        )

    def test_spec_can_name_the_judge(self, kon):
        add_target_and_judge(kon)
        assert self.make_spec(kon, "judge").recommended_llm_client_enum == "judge"

    def test_spec_accepts_an_enum_member_and_saves_its_value(self, kon):
        with pytest.warns(DeprecationWarning):
            kon.add_openai(api_key="k", default_model="gpt-4o", default_embedding_model="e")
        spec = self.make_spec(kon, SyncLLMClientEnum.OPENAI)
        assert json.loads(spec.model_dump_json())["recommended_llm_client_enum"] == "OPENAI"

    def test_spec_without_a_client_uses_the_default_clients_name(self, kon):
        add_target_and_judge(kon)
        assert self.make_spec(kon).recommended_llm_client_enum == "target"

    def test_spec_without_any_client_raises(self, kon):
        with pytest.raises(ValueError, match="No default LLM client"):
            self.make_spec(kon)

    def test_evaluation_metadata_records_the_judge_name_and_model(self, kon, tmp_path):
        add_target_and_judge(kon)
        evaluator = kon.create_evaluator([self.make_spec(kon, "judge")])
        (metadata,) = evaluator._create_metadata_list(
            kon.client_registry, tmp_path / "evaluated.json"
        )
        assert metadata.evaluator_client_enum == "judge"
        assert metadata.evaluator_model == "gemini/gemini-2.5-flash"

    def test_unregistered_judge_in_a_spec_names_the_missing_client(self, kon, tmp_path):
        kon.add_litellm(name="target", model="openai/gpt-4o", api_key="k")
        evaluator = kon.create_evaluator([self.make_spec(kon, "judge")])
        with pytest.raises(ValueError, match="judge"):
            evaluator._create_metadata_list(kon.client_registry, tmp_path / "e.json")

    def test_the_judge_client_does_the_evaluating_not_the_target(self, kon, tmp_path):
        add_target_and_judge(kon)
        evaluator = kon.create_evaluator([self.make_spec(kon, "judge")])
        (metadata,) = evaluator._create_metadata_list(
            kon.client_registry, tmp_path / "evaluated.json"
        )
        target, judge = kon.get_client("target"), kon.get_client("judge")
        with (
            patch.object(type(evaluator), "_create_context", return_value="ctx"),
            patch.object(judge, "prompt_and_extract_tags", return_value={"quality": ["good"]}) as judge_call,
            patch.object(target, "prompt_and_extract_tags") as target_call,
        ):
            output = evaluator._perform_single_evaluation(
                kon.client_registry,
                metadata,
                type("R", (), {"identifier": "r1"})(),  # type: ignore[arg-type]
                "error",
            )
        assert output.evaluation_outcome == "good"
        assert judge_call.call_args.kwargs["ai_model"] == "gemini/gemini-2.5-flash"
        target_call.assert_not_called()

    def test_old_saved_evaluation_with_an_enum_value_uses_that_registered_client(self, kon):
        with pytest.warns(DeprecationWarning):
            kon.add_openai(api_key="k", default_model="gpt-4o", default_embedding_model="e")
        metadata = make_evaluation_metadata("OPENAI")
        evaluator = kon.create_evaluator([self.make_spec(kon, "OPENAI")])
        judge = kon.get_client("OPENAI")
        with (
            patch.object(type(evaluator), "_create_context", return_value="ctx"),
            patch.object(judge, "prompt_and_extract_tags", return_value={"t": ["a"]}) as call,
        ):
            evaluator._perform_single_evaluation(
                kon.client_registry,
                metadata,
                type("R", (), {"identifier": "r1"})(),  # type: ignore[arg-type]
                "error",
            )
        call.assert_called_once()
