"""Named provider catalogues backed by my-llm-py profiles."""

from __future__ import annotations

from copy import deepcopy

from my_llm.my_llm import MyLLM
from my_llm.prebuilt.hooks.openai_chat.hook import chat_semantic_loss_hook
from my_llm.profile.model_profile import ModelProfile
from my_llm.profile.provider_profile import ProviderProfile


class BaseProvider:
    """Manage named catalogues; leave profile resolution and inference to MyLLM.

    Registry reads and writes copy configuration. Modify ``profile`` with the
    library's add_models/delete_model methods, then register the changed copy.
    """

    def __init__(
        self,
        name: str,
        profile: ProviderProfile,
    ) -> None:
        """Own a named provider catalogue by copying its complete profile.

        Args:
            name: Nonempty registry name, normalized with strip().lower().
            profile: ProviderProfile containing connection settings and models.

        Raises:
            ValueError: name is not a nonempty string.
            TypeError: profile is not a ProviderProfile.

        Constructing a catalogue does not register it or create an SDK client.
        Later edits to the supplied profile do not change this catalogue.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("provider name must be a non-empty string")
        if not isinstance(profile, ProviderProfile):
            raise TypeError("profile must be a my_llm.ProviderProfile")
        self.name = name.strip().lower()
        self.profile = deepcopy(profile)

    @classmethod
    def get(cls, name: str) -> BaseProvider:
        """Return an independent copy of a registered provider, including models.

        Names are stripped and lowercased. Changes to the returned catalogue
        never modify the registry; register it again to publish changes.
        Raises TypeError for a non-string name and ValueError for an unknown name.
        """
        from my_llm.prebuilt.provider.registry import PROVIDERS

        if not isinstance(name, str):
            raise TypeError("provider must be a string")
        try:
            return deepcopy(PROVIDERS[name.strip().lower()])
        except KeyError:
            raise ValueError(
                f"unknown provider {name!r}; choose from {cls.list_providers()}"
            ) from None

    @classmethod
    def register(cls, provider: BaseProvider, *, replace_existing: bool = False) -> None:
        """Store a copy of provider in the process-local catalogue registry.

        Args:
            provider: BaseProvider or one of its subclasses.
            replace_existing: Allow replacing an existing entry with the same name.

        Returns:
            None. Future get() calls see the stored snapshot; existing copies
            and MyLLM instances keep their own configurations.

        Raises:
            TypeError: provider is not a BaseProvider.
            ValueError: its name already exists and replacement is disabled.
        """
        from my_llm.prebuilt.provider.registry import PROVIDERS

        if not isinstance(provider, BaseProvider):
            raise TypeError("provider must be a BaseProvider")
        if provider.name in PROVIDERS and not replace_existing:
            raise ValueError(f"provider {provider.name!r} is already registered")
        PROVIDERS[provider.name] = deepcopy(provider)

    @classmethod
    def list_providers(cls) -> list[str]:
        """Return registered names in insertion order as a new list.

        The initial entries are openai, deepseek, moonshot, mimo, anthropic and
        custom. Importing the registry constructs profiles without network I/O.
        """
        from my_llm.prebuilt.provider.registry import PROVIDERS

        return list(PROVIDERS)

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove an exact registry name; raise KeyError when it is absent.

        This method does not normalize name. Existing provider copies and MyLLM
        instances remain usable. Returns None.
        """
        from my_llm.prebuilt.provider.registry import PROVIDERS

        del PROVIDERS[name]

    def list_models(self) -> list[ModelProfile]:
        """Return a new catalogue list containing this instance's model objects.

        Editing the list does not change the catalogue. Editing a model changes
        this provider copy, but not the registry or existing MyLLM instances.
        """
        return self.profile.list_models()

    def get_profile(self) -> ProviderProfile:
        """Return this catalogue's mutable profile, including its model entries.

        The profile is borrowed without another copy. Mutations affect this
        provider instance; register it again to update the registry snapshot.
        """
        return self.profile

    def get_model(self, model: str) -> ModelProfile:
        """Return the owned model matching an exact, case-sensitive model ID.

        The returned object is shared with this catalogue. Raises TypeError for
        a non-string ID and ValueError when the model is absent.
        """
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        for preset in self.profile.list_models():
            if preset.model.default_value == model:
                return preset
        available = [preset.model.default_value for preset in self.profile.list_models()]
        raise ValueError(f"unknown model {model!r} for {self.name!r}; choose from {available}")

    def create_llm(self, model: str) -> MyLLM:
        """Create a middleware runtime with message translation caching disabled.

        Args:
            model: Exact model ID in this provider's catalogue.

        Returns:
            A MyLLM snapshot using stdio_protocol="middleware" and
            enable_message_cache=False. Pass per-call credentials to generate().
            Resolved Chat profiles use semantic_loss_protocol="hook" and
            chat_semantic_loss_hook; other protocols use "ignore". Subsequent
            changes to the catalogue do not affect the returned runtime.

        Raises:
            TypeError: model is not a string.
            ValueError: model is absent from the catalogue.

        Invalid profile and missing SDK errors propagate from MyLLM. SDK clients
        and provider requests are created by generate(), not by this factory.
        To choose different stdio, loss or cache settings, pass get_profile()
        and get_model(model) to MyLLM directly.
        """
        selected = self.get_model(model)
        profile = self.get_profile()
        llm = MyLLM(
            provider=profile,
            model=selected,
            stdio_protocol="middleware",
            semantic_loss_protocol="ignore",
            enable_message_cache=False,
        )
        if llm.resolved_profile.protocol == "openai_chat":
            llm.set_semantic_loss_policy(
                semantic_loss_protocol="hook",
                input_semantic_loss_hook=chat_semantic_loss_hook,
            )
        return llm
