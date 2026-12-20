"""Optional SDK isolation in fresh interpreters, independent of test collection."""

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("installed", [None, "openai", "anthropic"])
def test_only_installed_sdks_are_required(installed):
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        installed = sys.argv[1]
        sdks = {"openai", "anthropic"}
        blocked = (sdks - {installed}) | {"ollama", "google.genai"}

        class MissingSDK(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                for sdk in blocked:
                    if fullname == sdk or fullname.startswith(sdk + "."):
                        raise ModuleNotFoundError(fullname, name=sdk)

        sys.meta_path.insert(0, MissingSDK())

        import my_llm
        import my_llm.codec
        from my_llm.prebuilt import BaseProvider

        for name in BaseProvider.list_providers():
            assert BaseProvider.get(name).name == name

        protocols = {
            "openai": ("openai_chat", "openai_responses"),
            "anthropic": ("anthropic",),
        }
        for name in ("ChatCompletionsCodec", "ResponsesCodec", "AnthropicCodec"):
            assert not hasattr(my_llm.codec, name)
        converter = my_llm.MyCodec()
        assert set(converter._codecs) == set(protocols.get(installed, ()))
        assert "GeminiCodec" not in my_llm.codec.__all__
        assert not hasattr(my_llm.codec, "GeminiCodec")
        for action in (
            lambda: converter.encode(messages=[], input_format="gemini"),
            lambda: my_llm.resolve_profiles(
                my_llm.ProviderProfile(protocol=my_llm.Config(default_value="gemini")),
                my_llm.ModelProfile(model=my_llm.Attribute(default_value="demo")),
            ),
        ):
            try:
                action()
            except my_llm.UnsupportedProviderError:
                pass
            else:
                raise AssertionError("removed protocol was registered")
        assert "OllamaCodec" not in my_llm.codec.__all__
        assert not hasattr(my_llm.codec, "OllamaCodec")
        try:
            converter.encode(messages=[], input_format="ollama")
        except my_llm.UnsupportedProviderError:
            pass
        else:
            raise AssertionError("removed protocol was registered")
        for sdk, names in protocols.items():
            for protocol in names:
                if sdk == installed:
                    profile = my_llm.resolve_profiles(
                        my_llm.ProviderProfile(protocol=my_llm.Config(default_value=protocol)),
                        my_llm.ModelProfile(model=my_llm.Attribute(default_value="demo")),
                    )
                    assert profile.protocol == protocol
                    assert converter.encode(messages=[], input_format=protocol).messages == []
                    message = {"role": "user", "content": "hello"}
                    if protocol == "openai_responses":
                        continue
                    result = converter.convert(
                        messages=[message], input_format=protocol, target_format=protocol
                    )
                    assert result["messages"]
                    continue
                extra = sdk
                for action in (
                    lambda: converter.encode(messages=[], input_format=protocol),
                    lambda: my_llm.resolve_profiles(
                        my_llm.ProviderProfile(protocol=my_llm.Config(default_value=protocol)),
                        my_llm.ModelProfile(model=my_llm.Attribute(default_value="demo")),
                    ),
                ):
                    try:
                        action()
                    except ModuleNotFoundError as exc:
                        assert f"my-llm-py[{extra}]" in str(exc), str(exc)
                    else:
                        raise AssertionError("missing SDK did not fail")
        assert not any(
            name == sdk or name.startswith(sdk + ".")
            for name in sys.modules for sdk in blocked
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, installed or ""], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_broken_sdk_dependency_is_not_silently_ignored():
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BrokenSDK(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "openai":
                    raise ModuleNotFoundError("broken SDK dependency", name="missing_transitive")

        sys.meta_path.insert(0, BrokenSDK())
        try:
            import my_llm
        except ModuleNotFoundError as exc:
            assert exc.name == "missing_transitive"
        else:
            raise AssertionError("broken SDK was silently ignored")
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
