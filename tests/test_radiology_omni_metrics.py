from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from radiology_omni.data import (
    EXPECTED_SELECTIONS,
    TestDataAccessError,
    load_jsonl,
    load_training_selections,
)
from radiology_omni.green import (
    DEFAULT_GREEN_BASE_URL,
    GREEN_API_TOKEN_ENV,
    GREEN_SERVICE_CONTRACT,
    GREEN_SOURCE_COMMIT,
    GREEN_MODEL_NAME,
    GREEN_URL_ENV,
    GreenClient,
    GreenDependencyError,
    GreenModelRuntime,
    GreenUnavailableError,
    GreenValidationError,
    InMemoryGreenCache,
    _bearer_authorized,
    green_cache_key,
    resolve_green_url,
)
from radiology_omni import metrics
from radiology_omni.metrics import (
    MetricError,
    composite_score,
    mean_components,
    rouge_l_f1,
    score_components,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_loads_exact_training_inventory(self) -> None:
        selections = load_training_selections(WORKSPACE_ROOT / "dataset_jsonl")
        self.assertEqual(tuple(selections), EXPECTED_SELECTIONS)
        self.assertEqual([len(value) for value in selections.values()], [20] * 8)
        self.assertEqual(
            len({example.record_id for value in selections.values() for example in value.examples}),
            160,
        )

    def test_refuses_test_path_before_reading(self) -> None:
        sealed = WORKSPACE_ROOT / "dataset_jsonl" / "CXR" / "test" / "R1" / "R1_test.jsonl"
        with self.assertRaises(TestDataAccessError):
            load_jsonl(sealed)


class FakeRougeScorer:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure
        self.calls: list[tuple[str, str]] = []

    def score(self, target: str, prediction: str):
        self.calls.append((target, prediction))
        return {"rougeL": SimpleNamespace(fmeasure=self.fmeasure)}


class MetricTests(unittest.TestCase):
    def test_composite_is_unweighted_mean(self) -> None:
        self.assertAlmostEqual(composite_score(0.6, 0.8), 0.7)

    def test_score_components_keeps_both_metrics(self) -> None:
        scorer = FakeRougeScorer(0.8)
        result = score_components(
            green=0.6,
            reference="reference report",
            hypothesis="generated report",
            scorer=scorer,
        )
        self.assertEqual(scorer.calls, [("reference report", "generated report")])
        self.assertAlmostEqual(result.green, 0.6)
        self.assertAlmostEqual(result.rouge_l, 0.8)
        self.assertAlmostEqual(result.composite, 0.7)

    def test_default_rouge_constructs_stemmed_rouge_l(self) -> None:
        constructor_calls: list[tuple[list[str], bool]] = []

        class StubScorer(FakeRougeScorer):
            def __init__(self, names, use_stemmer):
                constructor_calls.append((names, use_stemmer))
                super().__init__(0.75)

        package = ModuleType("rouge_score")
        scorer_module = ModuleType("rouge_score.rouge_scorer")
        scorer_module.RougeScorer = StubScorer
        package.rouge_scorer = scorer_module
        old_scorer = metrics._ROUGE_SCORER
        metrics._ROUGE_SCORER = None
        try:
            with mock.patch.dict(
                sys.modules,
                {"rouge_score": package, "rouge_score.rouge_scorer": scorer_module},
            ):
                self.assertAlmostEqual(rouge_l_f1("reference", "hypothesis"), 0.75)
        finally:
            metrics._ROUGE_SCORER = old_scorer
        self.assertEqual(constructor_calls, [(["rougeL"], True)])

    def test_macro_average_and_invalid_scores(self) -> None:
        first = score_components(
            green=0.4,
            reference="a",
            hypothesis="b",
            scorer=FakeRougeScorer(0.6),
        )
        second = score_components(
            green=0.8,
            reference="a",
            hypothesis="b",
            scorer=FakeRougeScorer(1.0),
        )
        mean = mean_components([first, second])
        self.assertAlmostEqual(mean.green, 0.6)
        self.assertAlmostEqual(mean.rouge_l, 0.8)
        self.assertAlmostEqual(mean.composite, 0.7)
        with self.assertRaises(MetricError):
            composite_score(1.01, 0.5)


class ResolveGreenUrlTests(unittest.TestCase):
    def test_cli_value_wins_over_everything(self) -> None:
        with mock.patch.dict("os.environ", {GREEN_URL_ENV: "http://env.example"}):
            resolved = resolve_green_url(
                "http://cli.example", prompt=lambda _: self.fail("must not prompt")
            )
        self.assertEqual(resolved, "http://cli.example")

    def test_env_var_wins_when_no_cli_value(self) -> None:
        with mock.patch.dict("os.environ", {GREEN_URL_ENV: "http://env.example"}):
            resolved = resolve_green_url(
                None, prompt=lambda _: self.fail("must not prompt")
            )
        self.assertEqual(resolved, "http://env.example")

    def test_prompts_interactively_when_nothing_else_is_set(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            resolved = resolve_green_url(None, prompt=lambda _: "http://typed.example")
        self.assertEqual(resolved, "http://typed.example")

    def test_empty_prompt_response_falls_back_to_default(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            resolved = resolve_green_url(None, prompt=lambda _: "   ")
        self.assertEqual(resolved, DEFAULT_GREEN_BASE_URL)

    def test_empty_cli_and_env_values_are_treated_as_unset(self) -> None:
        with mock.patch.dict("os.environ", {GREEN_URL_ENV: ""}, clear=True):
            resolved = resolve_green_url("", prompt=lambda _: "http://typed.example")
        self.assertEqual(resolved, "http://typed.example")


class GreenClientTests(unittest.TestCase):
    def test_health_score_and_content_cache(self) -> None:
        calls: list[tuple[str, str, object]] = []

        def transport(method, url, payload, timeout, headers):
            calls.append((method, url, payload))
            if url.endswith("/health"):
                return {
                    "status": "ok",
                    "ready": True,
                    "model": GREEN_MODEL_NAME,
                    "source_commit": GREEN_SOURCE_COMMIT,
                    "contract": GREEN_SERVICE_CONTRACT,
                }
            return {"score": 0.73, "model": GREEN_MODEL_NAME}

        client = GreenClient(
            transport=transport,
            cache=InMemoryGreenCache(),
            retries=0,
        )
        self.assertTrue(client.health().ready)
        self.assertAlmostEqual(client.score("reference", "hypothesis"), 0.73)
        self.assertAlmostEqual(client.score("reference", "hypothesis"), 0.73)
        self.assertEqual([call[0] for call in calls], ["GET", "POST"])

    def test_environment_token_is_sent_as_bearer_and_never_exposed_in_error(self) -> None:
        secret = "unit-test-green-secret"
        captured_headers: list[dict[str, str]] = []

        def transport(method, url, payload, timeout, headers):
            captured_headers.append(dict(headers))
            raise RuntimeError(secret)

        with mock.patch.dict("os.environ", {GREEN_API_TOKEN_ENV: secret}, clear=False):
            client = GreenClient(transport=transport, retries=0)
            with self.assertRaises(GreenUnavailableError) as context:
                client.health()

        self.assertEqual(captured_headers, [{"Authorization": f"Bearer {secret}"}])
        self.assertNotIn(secret, str(context.exception))
        self.assertNotIn(secret, repr(client))

    def test_bearer_validation_uses_constant_time_comparison(self) -> None:
        with mock.patch("radiology_omni.green.hmac.compare_digest", return_value=True) as compare:
            self.assertTrue(_bearer_authorized("Bearer supplied", "expected"))
        compare.assert_called_once_with(b"Bearer supplied", b"Bearer expected")
        self.assertTrue(_bearer_authorized(None, None))

    def test_empty_environment_token_is_rejected(self) -> None:
        with mock.patch.dict("os.environ", {GREEN_API_TOKEN_ENV: ""}, clear=False):
            with self.assertRaises(GreenValidationError):
                GreenClient()

    def test_bearer_token_cannot_be_sent_to_plaintext_remote_host(self) -> None:
        with mock.patch.dict("os.environ", {GREEN_API_TOKEN_ENV: "secret"}, clear=False):
            with self.assertRaisesRegex(GreenValidationError, "only over HTTPS"):
                GreenClient(base_url="http://example.invalid")
            GreenClient(base_url="http://127.0.0.1:8765")
            GreenClient(base_url="https://secure-green.example")

    def test_retries_without_network(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def transport(method, url, payload, timeout, headers):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError("temporary")
            return {"score": 0.5, "model": GREEN_MODEL_NAME}

        client = GreenClient(
            transport=transport,
            cache=InMemoryGreenCache(),
            retries=1,
            backoff_seconds=0.25,
            sleep=sleeps.append,
        )
        self.assertEqual(client.score("reference", "hypothesis"), 0.5)
        self.assertEqual(attempts, 2)
        self.assertEqual(sleeps, [0.25])

    def test_invalid_response_and_failed_health_are_rejected(self) -> None:
        bad_score = GreenClient(
            transport=lambda *args: {"score": 4.2},
            cache=InMemoryGreenCache(),
            retries=0,
        )
        with self.assertRaises(GreenValidationError):
            bad_score.score("reference", "hypothesis")

        not_ready = GreenClient(
            transport=lambda *args: {
                "status": "loading",
                "ready": False,
                "model": GREEN_MODEL_NAME,
            },
            retries=0,
        )
        with self.assertRaises(GreenUnavailableError):
            not_ready.health()

    def test_process_global_score_semaphore_serializes_clients(self) -> None:
        state_lock = threading.Lock()
        active = 0
        maximum_active = 0

        def transport(method, url, payload, timeout, headers):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.02)
            with state_lock:
                active -= 1
            return {"score": 0.5, "model": GREEN_MODEL_NAME}

        first = GreenClient(transport=transport, cache=InMemoryGreenCache(), retries=0)
        second = GreenClient(transport=transport, cache=InMemoryGreenCache(), retries=0)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda item: item[0].score("reference", item[1]),
                    [(first, "one"), (second, "two")],
                )
            )
        self.assertEqual(results, [0.5, 0.5])
        self.assertEqual(maximum_active, 1)

    def test_cache_key_covers_reference_hypothesis_and_model(self) -> None:
        base = green_cache_key("reference", "hypothesis")
        self.assertEqual(len(base), 64)
        self.assertNotEqual(base, green_cache_key("other", "hypothesis"))
        self.assertNotEqual(base, green_cache_key("reference", "other"))
        self.assertNotEqual(base, green_cache_key("reference", "hypothesis", model_name="other"))


class FakeInferenceMode:
    def __init__(self, owner) -> None:
        self.owner = owner

    def __enter__(self):
        self.owner.inference_entries += 1

    def __exit__(self, exc_type, exc, traceback):
        return False


class FakeCuda:
    def __init__(self) -> None:
        self.empty_cache_calls = 0

    def is_available(self) -> bool:
        return True

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


class FakeTorch:
    def __init__(self) -> None:
        self.cuda = FakeCuda()
        self.inference_entries = 0

    def inference_mode(self) -> FakeInferenceMode:
        return FakeInferenceMode(self)


class FakeGreenModel:
    def __init__(self) -> None:
        self.batch_size = 99
        self.calls: list[tuple[list[str], list[str]]] = []

    def __call__(self, references, hypotheses):
        self.calls.append((references, hypotheses))
        return 0.73, 0.0, [0.73], "summary", object()


class GreenRuntimeTests(unittest.TestCase):
    def test_exact_greenmetrics_model_contract_with_fakes(self) -> None:
        torch = FakeTorch()
        model = FakeGreenModel()
        factory_calls: list[tuple[str, str]] = []

        def factory(model_name: str, output_dir: str):
            factory_calls.append((model_name, output_dir))
            return model

        runtime = GreenModelRuntime(
            model_factory=factory,
            torch_module=torch,
            output_dir=".",
        )
        runtime.load()
        result = runtime.score("reference report", "generated report")
        self.assertEqual(factory_calls, [(GREEN_MODEL_NAME, ".")])
        self.assertEqual(model.batch_size, 1)
        self.assertEqual(model.calls, [(["reference report"], ["generated report"])])
        self.assertEqual(torch.inference_entries, 1)
        self.assertGreaterEqual(torch.cuda.empty_cache_calls, 3)
        self.assertAlmostEqual(result, 0.73)
        self.assertEqual(runtime.health()["status"], "ok")

    def test_cpu_only_runtime_fails_before_model_factory(self) -> None:
        torch = FakeTorch()
        torch.cuda.is_available = lambda: False
        factory = mock.Mock()
        runtime = GreenModelRuntime(model_factory=factory, torch_module=torch)

        with self.assertRaisesRegex(GreenDependencyError, "requires a CUDA GPU"):
            runtime.load()

        factory.assert_not_called()
        self.assertFalse(runtime.ready)


if __name__ == "__main__":
    unittest.main()
